"""仿评测协议的两两训练对：L1 top-30 内部，(正例 vs 非正例)，排除全部未来正例。

与最终评测（build_goodreads_l2_v2 排序网络）完全同分布：
- 用户 = 全部 valid 用户（catalog_eval(valid, cap=None)，8,911 人）——L1 在全量
  train 上训练，valid 正例对 L1 是 honest held-out（与 test 评测同性质）；
- 候选 = L1（Graph-hybrid 冻结公式）top-30，掩 train 已读；
- target = 该用户 valid 正例 ∩ top-30；
- 负例 = top-30 内**非该用户任何未来正例**（valid∪test 4-5★ 全部排除——修掉
  旧构造把未来正例当负例的标签污染）；
- 每 target 采 --n-neg 个负例；用户级 80/20 切分 train/监控。

    PYTHONPATH=src:scripts:../reco-recall/scripts:../reco_alg-data-mining/startlux_service \\
      python scripts/build_pairwise_evalmimic.py --device cuda
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

PROC = Path("data/processed_goodreads")
OUTP = Path("outputs/profiles_pool")
T0 = time.perf_counter()
INSTRUCTIONS = ("Based on the reader's taste profile, which of these two books would "
                "the reader enjoy more? Choose the one they'd like better.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--n-neg", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-prefix", default="outputs/pairwise_evalmimic")
    args = ap.parse_args()

    from recommender.goodreads import load_goodreads, n_items
    from recommender.ranking import catalog_eval, interactions
    from run_goodreads_benchmark import cf_scores, scaled, latent_scores

    data = load_goodreads(str(PROC / "goodreads.npz"))
    ni = n_items(data)
    positive = interactions(data, 4)
    features = np.load(PROC / "aspect_features.npz")
    quality = (features["pos"] - features["neg"]) / (features["pos"] + features["neg"] + 3)
    sel = json.loads(Path("docs/benchmark_v2_selection.json").read_text())["selection"]
    z = np.load("outputs/graph_runs/lightgcn-s2028/factors.npz")

    ev = catalog_eval(data, "valid", cap=None)  # 全部 valid 用户（honest held-out）
    users = ev["users"].astype(np.int64)
    train_seen = interactions(data).tocsr()  # train 已读（掩码用）
    print(f"users={len(users)} {time.perf_counter() - T0:.0f}s", flush=True)

    # 每个用户的全部未来正例（valid ∪ test，4-5★）——负例排除集
    future_pos: dict[int, set[int]] = {}
    for split in ("valid", "test"):
        part = data[split]
        keep = part["rating"] >= 4
        for u, b in zip(part["user"][keep], part["item"][keep]):
            future_pos.setdefault(int(u), set()).add(int(b))

    item_prof = json.loads((OUTP / ("item_profiles_v3.json" if __import__("os").environ.get("PROFILES_V3") else "item_profiles.json")).read_text())
    import os as _os
    _upf = "valid_v2_user_profiles_v3.json" if _os.environ.get("PROFILES_V3") else "valid_v2_user_profiles.json"
    user_prof = json.loads((OUTP / _upf).read_text())
    meta_title = {}
    for line in (PROC / "book_text.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            meta_title[parts[0]] = parts[1]
    books = (PROC / "books.txt").read_text(encoding="utf-8").split()

    def opt_text(it):
        p = item_prof.get(str(int(it)))
        return p if p else meta_title.get(books[int(it)], books[int(it)])

    rng = np.random.default_rng(args.seed)
    user_order = rng.permutation(len(users))
    n_train_users = int(len(users) * 0.8)
    train_users = set(users[user_order[:n_train_users]].tolist())

    B = 2048
    n_train = n_val = 0
    fh_tr = open(f"{args.out_prefix}_train.jsonl", "w", encoding="utf-8")
    fh_va = open(f"{args.out_prefix}_val.jsonl", "w", encoding="utf-8")
    eligible = np.zeros(ni, dtype=bool)
    eligible[ev["pool"]] = True

    def zrow(row, mask):
        v = row.astype(np.float64)
        m = v[mask].mean()
        sd = v[mask].std()
        out = np.zeros_like(v, dtype=np.float32)
        out[mask] = ((v - m) / max(sd, 1e-8))[mask]
        return out

    for start in range(0, len(users), B):
        uids = users[start: start + B]
        cf = cf_scores(positive, positive, uids, args.device)
        graph = latent_scores(z["users"], z["items"], uids, args.device)
        if not isinstance(graph, np.ndarray):
            graph = graph.cpu().numpy()
        if not isinstance(cf, np.ndarray):
            cf = cf.cpu().numpy()
        aspect = (features["weights"][uids] @ quality.T).astype(np.float32)
        for k, u in enumerate(uids):
            u = int(u)
            cols = train_seen.indices[train_seen.indptr[u]: train_seen.indptr[u + 1]]
            mask = eligible.copy()
            mask[cols] = False
            sc = zrow(graph[k], mask) + sel["Graph-hybrid"]["cf_weight"] * zrow(cf[k], mask) \
                + sel["Graph-hybrid"]["beta"] * aspect[k]
            sc[cols] = -np.inf
            sc[~eligible] = -np.inf
            top = np.argsort(-sc, kind="stable")[: args.topk]
            top_set = set(int(x) for x in top)

            pr = ev["positive"][start + k]
            pos_cols = set(pr.indices.tolist()) if pr.nnz else set()
            targets = [int(x) for x in top if int(x) in pos_cols]
            if not targets:
                continue
            fpos = future_pos.get(u, set())
            negs = [int(x) for x in top if int(x) not in fpos]
            if not negs:
                continue
            up = user_prof.get(str(u))
            if not up:
                continue
            fh = fh_tr if u in train_users else fh_va
            for tgt in targets:
                tp = opt_text(tgt)
                picked = rng.choice(len(negs), size=min(args.n_neg, len(negs)),
                                    replace=False)
                for pi in picked:
                    neg = negs[int(pi)]
                    nt = opt_text(neg)
                    if rng.random() < 0.5:
                        opts, ans = [{"id": "A", "criterion": tp},
                                     {"id": "B", "criterion": nt}], 0
                    else:
                        opts, ans = [{"id": "A", "criterion": nt},
                                     {"id": "B", "criterion": tp}], 1
                    fh.write(json.dumps({"user": u, "target": tgt, "neg": neg,
                                         "type": "choice", "state": up,
                                         "instructions": INSTRUCTIONS,
                                         "options": opts, "answer": ans},
                                        ensure_ascii=False) + "\n")
                    if u in train_users:
                        n_train += 1
                    else:
                        n_val += 1
        if (start // B) % 2 == 0:
            print(f"  {start + len(uids)}/{len(users)} train={n_train} val={n_val} "
                  f"{time.perf_counter() - T0:.0f}s", flush=True)
    fh_tr.close()
    fh_va.close()
    print(f"saved train={n_train} val={n_val} "
          f"({args.out_prefix}_train/_val.jsonl) {time.perf_counter() - T0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
