"""Train BPR-MF / LightGCN, optionally with explicit-low-rating pairwise loss.

Only train interactions enter gradients or the graph; only valid selects checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import bmat, diags
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recommender.goodreads import load_goodreads
from recommender.ranking import catalog_eval, interactions, ranking_metrics, top_catalog


class LightGCN(nn.Module):
    def __init__(self, users, items, dim, layers, adjacency):
        super().__init__()
        self.users, self.layers, self.adjacency = users, layers, adjacency
        self.embedding = nn.Embedding(users + items, dim)
        nn.init.normal_(self.embedding.weight, std=0.1)

    def forward(self):
        x = self.embedding.weight
        vectors = [x]
        for _ in range(self.layers):
            x = torch.sparse.mm(self.adjacency, x)
            vectors.append(x)
        x = torch.stack(vectors).mean(dim=0)
        return x[:self.users], x[self.users:]


def make_adjacency(positive, device):
    graph = bmat([[None, positive], [positive.T, None]], format="csr")
    degree = np.asarray(graph.sum(axis=1)).ravel()
    inv = np.zeros_like(degree)
    inv[degree > 0] = degree[degree > 0] ** -0.5
    graph = (diags(inv) @ graph @ diags(inv)).tocoo()
    indices = torch.tensor(np.stack((graph.row, graph.col)), dtype=torch.long, device=device)
    return torch.sparse_coo_tensor(indices, torch.tensor(graph.data, device=device),
                                   graph.shape, device=device).coalesce()


def sample_unobserved(users, pool, seen, rng, hard_pool=None, hard_frac=0.0):
    negatives = rng.choice(pool, len(users))
    if hard_pool is not None and hard_frac > 0:
        pick = rng.random(len(users)) < hard_frac
        for idx in np.flatnonzero(pick):
            hp = hard_pool.get(int(users[idx]))
            if hp is not None and len(hp):
                negatives[idx] = hp[rng.integers(len(hp))]
    bad = np.asarray(seen[users, negatives]).ravel() > 0
    while bad.any():
        negatives[bad] = rng.choice(pool, bad.sum())
        bad = np.asarray(seen[users, negatives]).ravel() > 0
    return negatives


def evaluate_factors(uf, itf, ev):
    tops = []
    for start in range(0, len(ev["users"]), 128):
        end = min(start + 128, len(ev["users"]))
        scores = (uf[ev["users"][start:end]] @ itf.T).cpu().numpy()
        batch_ev = dict(ev, seen=ev["seen"][start:end])
        tops.append(top_catalog(scores, batch_ev))
    return ranking_metrics(np.concatenate(tops), ev)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed_goodreads/goodreads.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--negative-weight", type=float, default=0)
    ap.add_argument("--hard-topk", type=int, default=0,
                    help=">0 启用难负例 BPR：每 hard-refresh 轮用当前模型 top-K 未读项做难负例池")
    ap.add_argument("--hard-frac", type=float, default=0.5, help="难负例采样占比")
    ap.add_argument("--hard-refresh", type=int, default=5, help="难负例池刷新间隔（epoch）")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--reg", type=float, default=0.0001)
    ap.add_argument("--valid-users", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.set_num_threads(8)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_goodreads(args.data)
    seen = interactions(data).astype(bool)
    positive = interactions(data, rating_min=4)
    negative = interactions(data, rating_max=2)
    nu, ni = positive.shape
    pool = np.flatnonzero(seen.getnnz(axis=0))
    pu, pi = positive.nonzero()
    has_low = negative.getnnz(axis=1) > 0
    valid = catalog_eval(data, "valid", cap=args.valid_users)
    adjacency = make_adjacency(positive, args.device) if args.layers else None
    model = LightGCN(nu, ni, args.dim, args.layers, adjacency).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history, best, stale = [], -1, 0
    started = time.time()
    hard_pool = None
    pos_users = np.unique(pu)
    in_pool = np.zeros(ni, dtype=bool)
    in_pool[pool] = True
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(pu))
        losses = []
        for start in range(0, len(order), args.batch_size):
            selection = order[start:start + args.batch_size]
            u, i = pu[selection], pi[selection]
            j = sample_unobserved(u, pool, seen, rng, hard_pool, args.hard_frac)
            ut, it, jt = [torch.as_tensor(x, device=args.device, dtype=torch.long) for x in (u, i, j)]
            uf, itf = model()
            pos_score = (uf[ut] * itf[it]).sum(dim=1)
            neg_score = (uf[ut] * itf[jt]).sum(dim=1)
            loss = F.softplus(neg_score - pos_score).mean()
            if args.negative_weight and has_low[u].any():
                eligible = has_low[u]
                u_low = u[eligible]
                lo_start, lo_end = negative.indptr[u_low], negative.indptr[u_low + 1]
                low_items = negative.indices[lo_start + (rng.random(len(u_low)) * (lo_end - lo_start)).astype(int)]
                lowt = torch.as_tensor(low_items, device=args.device, dtype=torch.long)
                lowut = ut[torch.as_tensor(eligible, device=args.device)]
                low_score = (uf[lowut] * itf[lowt]).sum(dim=1)
                loss = loss + args.negative_weight * F.softplus(low_score - pos_score[torch.as_tensor(eligible, device=args.device)]).mean()
            raw_u = model.embedding(ut)
            raw_i = model.embedding(it + nu)
            raw_j = model.embedding(jt + nu)
            loss = loss + args.reg * (raw_u.square().sum() + raw_i.square().sum() + raw_j.square().sum()) / (2 * len(u))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                uf, itf = model()
                metrics = evaluate_factors(uf, itf, valid)
                if args.hard_topk > 0 and (hard_pool is None or epoch % args.hard_refresh == 0):
                    hard_pool = {}
                    for us in range(0, len(pos_users), 4096):
                        ub = pos_users[us:us + 4096]
                        sc = (uf[ub] @ itf.T).cpu().numpy()
                        rows, cols = seen[ub].nonzero()
                        sc[rows, cols] = -np.inf
                        sc[:, ~in_pool] = -np.inf
                        part = np.argpartition(-sc, args.hard_topk, axis=1)[:, :args.hard_topk]
                        for r, uu in enumerate(ub):
                            hard_pool[int(uu)] = part[r]
                    print(f"  hard_pool refreshed: {len(hard_pool)} users × top{args.hard_topk}",
                          flush=True)
            row = {"epoch": epoch, "loss": float(np.mean(losses)),
                   "seconds": round(time.time() - started, 1), "valid": metrics}
            history.append(row)
            print(json.dumps(row), flush=True)
            if metrics["ndcg@10"] > best:
                best, stale = metrics["ndcg@10"], 0
                np.savez_compressed(out / "factors.npz", users=uf.detach().cpu().numpy(),
                                    items=itf.detach().cpu().numpy())
                torch.save({"embedding": model.embedding.weight.detach().cpu(), "epoch": epoch}, out / "checkpoint.pt")
                best_epoch = epoch
            else:
                stale += 1
            (out / "training.json").write_text(json.dumps({"args": vars(args), "best_epoch": best_epoch,
                "best_valid_ndcg10": best, "history": history,
                "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
                "versions": {"torch": torch.__version__, "numpy": np.__version__},
                "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                "positive_interactions": len(pu), "graph_edges": int(positive.nnz * 2),
            }, indent=2), encoding="utf-8")
            if stale >= args.patience:
                break


if __name__ == "__main__":
    main()
