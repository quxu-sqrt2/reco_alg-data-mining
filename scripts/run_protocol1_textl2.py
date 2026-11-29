"""协议一下的文本 L2：target-centric 两两胜率 + 与 GraphEns 融合。

假设：文本 L2 的训练分布（target vs 随机负例）与协议一候选构造（99 随机+目标）
匹配，应显著有效（Amazon 线已验证 +120%）。

- L2-alone：rank(target) = 1 + #{候选 c: 模型偏好 c 胜过 target}（99 次两两比较，
  与 Amazon 抽样协议逐字一致）；
- 融合：score(c) = z(GraphEns)(c) + w·margin(c)，margin(c)=P(c 胜 target)−P(target 胜 c)，
  target 的 margin=0；w 在前 1000 测试用户上选，其余 5000 人报告（披露）；
- 对照：GraphEns 单独（协议一 0.4161）。

    PYTHONPATH=src:scripts:../reco-recall/scripts:../reco_alg-data-mining/startlux_service \\
      python scripts/run_protocol1_textl2.py --adapter outputs/a100_artifacts/pairwise_gr/adapter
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
RUNS = ["lgcn-d256x2", "lgcn-d128x3", "lgcn-d128x3-s2027", "lgcn-d128x3-s2028",
        "lgcn-d128x3-s2029", "lgcn-d128x3-s2030"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="outputs/a100_artifacts/pairwise_gr/adapter")
    ap.add_argument("--model", default="/data/AI/StartLux-Decision-0.8B")
    ap.add_argument("--users", type=int, default=6000)
    ap.add_argument("--w-grid", type=float, nargs="+", default=[0, 0.1, 0.2, 0.3, 0.5, 0.8])
    ap.add_argument("--pairs-chunk", type=int, default=384)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/protocol1_textl2_results.json")
    args = ap.parse_args()

    from recommender.goodreads import build_eval, load_goodreads
    from recommender.metrics import ndcg_at_k, recall_at_k
    from recommender.ranking import interactions
    from run_goodreads_benchmark import latent_scores, scaled
    from recommender.ranking import catalog_eval

    data = load_goodreads(str(PROC / "goodreads.npz"))
    positive = interactions(data, 4)
    ev = build_eval(data, n_users_cap=args.users, seed=0, min_item_count=20)
    users = ev["users"].astype(np.int64)
    print(f"protocol-1 users={len(users)} {time.perf_counter() - T0:.0f}s", flush=True)

    # GraphEns 全库分数（逐模型逐用户 z 化对齐尺度后平均；候选内融合时再 z 一次）
    zruns = {n: np.load(f"outputs/graph_runs/{n}/factors.npz") for n in RUNS}
    ens = np.zeros((len(users), zruns[RUNS[0]]["items"].shape[0]), dtype=np.float32)
    for n in RUNS:
        s = latent_scores(zruns[n]["users"], zruns[n]["items"], users, args.device)
        if not isinstance(s, np.ndarray):
            s = s.cpu().numpy()
        s = (s - s.mean(axis=1, keepdims=True)) / np.maximum(s.std(axis=1, keepdims=True), 1e-8)
        ens += s.astype(np.float32)
    ens /= len(RUNS)
    print(f"GraphEns scores ready {time.perf_counter() - T0:.0f}s", flush=True)

    item_prof = json.loads((OUTP / "item_profiles.json").read_text())
    user_prof = json.loads((OUTP / "test_v2_user_profiles.json").read_text())
    meta_title = {}
    for line in (PROC / "book_text.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            meta_title[parts[0]] = parts[1]
    books = (PROC / "books.txt").read_text(encoding="utf-8").split()

    def opt_text(it):
        p = item_prof.get(str(int(it)))
        return p if p else meta_title.get(books[int(it)], books[int(it)])

    from eval_pairwise_goodreads import load_model
    model = load_model(args.adapter, args.model)
    print(f"L2 model loaded adapter={args.adapter} {time.perf_counter() - T0:.0f}s", flush=True)

    rng = np.random.default_rng(0)
    n = len(users)
    l2_rank = np.zeros(n, dtype=np.int64)      # L2-alone 的 target 名次
    margin_all = np.zeros((n, 0), dtype=np.float32)  # 占位，逐用户存 dict
    margins = {}
    for pos in range(n):
        u = int(users[pos])
        cand = ev["items"][ev["indptr"][pos]: ev["indptr"][pos + 1]].astype(np.int64)
        tgt = int(ev["test_items"][pos])
        others = [int(c) for c in cand if int(c) != tgt]
        state = user_prof.get(str(u), "A reader with varied tastes.")
        tt = opt_text(tgt)
        questions, metas = {}, []
        for qi, c in enumerate(others):
            ot = opt_text(c)
            flip = bool(rng.integers(0, 2))
            questions[f"q{qi}"] = {"type": "choice", "instructions": INSTRUCTIONS,
                                   "criteria": {"A": ot if flip else tt,
                                                "B": tt if flip else ot}}
            metas.append((c, flip))
        wins = 0
        marg = {}
        for c0 in range(0, len(others), args.pairs_chunk):
            qs = {f"q{k}": questions[f"q{c0 + k}"] for k in range(min(args.pairs_chunk, len(others) - c0))}
            answers, _ = model.decide(state, qs)
            for k in range(len(qs)):
                c, flip = metas[c0 + k]
                p = answers[f"q{k}"]["probabilities"]
                pa, pb = p.get("A", 0.5), p.get("B", 0.5)
                p_tgt = pb if flip else pa
                p_oth = pa if flip else pb
                marg[c] = p_oth - p_tgt
                wins += p_oth > p_tgt
        l2_rank[pos] = 1 + wins
        margins[pos] = marg
        if pos % 500 == 0:
            nd = np.mean([1.0 / np.log2(r + 1) if r <= 10 else 0 for r in l2_rank[:pos + 1]])
            print(f"  {pos}/{n} l2_ndcg@10={nd:.4f} {time.perf_counter() - T0:.0f}s",
                  flush=True)

    nd_l2 = np.array([1.0 / np.log2(r + 1) if r <= 10 else 0.0 for r in l2_rank])
    rc_l2 = (l2_rank <= 10).astype(float)
    print(f"L2-alone: ndcg@10={nd_l2.mean():.4f} recall@10={rc_l2.mean():.4f}", flush=True)

    # ---- 融合：z(GraphEns) + w·margin，w 在前 1000 人选，后 5000 人报告 ----
    def fusion_ranks(w, idxs):
        ranks = np.zeros(len(idxs), dtype=np.int64)
        for k, pos in enumerate(idxs):
            cand = ev["items"][ev["indptr"][pos]: ev["indptr"][pos + 1]].astype(np.int64)
            tgt = int(ev["test_items"][pos])
            z = ens[pos, cand]
            z = (z - z.mean()) / max(z.std(), 1e-8)
            marg = margins[pos]
            sc = np.array([z[j] + w * marg.get(int(c), 0.0) for j, c in enumerate(cand)])
            ranks[k] = 1 + int((sc > sc[list(cand).index(tgt)]).sum())
        return ranks

    sel_idxs = np.arange(min(1000, n))
    rep_idxs = np.arange(min(1000, n), n)
    best_w, best_nd = 0.0, -1
    for w in args.w_grid:
        r = fusion_ranks(w, sel_idxs)
        nd = np.mean([1.0 / np.log2(x + 1) if x <= 10 else 0 for x in r])
        print(f"  w={w}: 选择集 ndcg@10={nd:.4f}", flush=True)
        if nd > best_nd:
            best_w, best_nd = w, nd
    r_rep = fusion_ranks(best_w, rep_idxs)
    nd_rep = np.array([1.0 / np.log2(x + 1) if x <= 10 else 0.0 for x in r_rep])
    rc_rep = (r_rep <= 10).astype(float)
    # GraphEns 单独（同报告集）
    ge_nd, ge_rc = [], []
    for pos in rep_idxs:
        cand = ev["items"][ev["indptr"][pos]: ev["indptr"][pos + 1]].astype(np.int64)
        tgt = int(ev["test_items"][pos])
        sc = ens[pos, cand]
        top = cand[np.argsort(-sc, kind="stable")[:10]]
        ge_nd.append(ndcg_at_k(top, {tgt}, 10))
        ge_rc.append(recall_at_k(top, {tgt}, 10))

    result = {
        "adapter": args.adapter, "users": n, "report_users": len(rep_idxs),
        "l2_alone": {"ndcg@10": float(nd_l2.mean()), "recall@10": float(rc_l2.mean())},
        "graphens_alone_report": {"ndcg@10": float(np.mean(ge_nd)),
                                  "recall@10": float(np.mean(ge_rc))},
        "fusion": {"w_selected": best_w,
                   "ndcg@10": float(nd_rep.mean()), "recall@10": float(rc_rep.mean())},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"saved {args.out} {time.perf_counter() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
