"""硬负例两两训练数据 v2：负例采自 L1（Graph-hybrid）的 top-50。

与重排任务同分布——评测时两两比较发生在「L1 top-30 内」，训练负例也应是
L1 认为高分的书（随机负例太弱，模型学不到硬负例区分）。
- 对 train_loo 的 13.5k 用户：L1 = graph + 1×cfz + 0.6×aspect（冻结选择），
  掩全部 train 已读（含 LOO target）→ top-50 → 采 20 硬负例 + 5 随机负例；
- 25 对/用户（target×每个负例），A/B 随机，格式与 v1 完全一致；
- 混入少量随机负例保留「目标 vs 弱负例」技能。

    PYTHONPATH=src:scripts:../reco-recall/scripts:../reco_alg-data-mining/startlux_service \\
      python scripts/build_pairwise_hardneg.py --device cuda --out outputs/pairwise_hardneg.jsonl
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
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--max-pos", type=int, default=2,
                    help="val 模式每用户最多取几个正例做 target")
    ap.add_argument("--n-hard", type=int, default=20)
    ap.add_argument("--n-random", type=int, default=5)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/pairwise_hardneg.jsonl")
    args = ap.parse_args()

    from profiles_common import pool_ids, train_loo, user_hist
    from recommender.goodreads import load_goodreads, n_items
    from recommender.ranking import interactions
    from run_goodreads_benchmark import cf_scores, scaled, latent_scores

    data = load_goodreads(str(PROC / "goodreads.npz"))
    pool = pool_ids(data)
    ni = n_items(data)
    positive = interactions(data, 4)
    all_inter = interactions(data)
    features = np.load(PROC / "aspect_features.npz")
    quality = (features["pos"] - features["neg"]) / (features["pos"] + features["neg"] + 3)
    if args.split == "train":
        users, targets = train_loo(data, seed=7)
        targets_by_user = {int(u): [int(t)] for u, t in zip(users, targets)}
        user_list = users
    else:
        from recommender.ranking import catalog_eval
        ev = catalog_eval(data, "valid", cap=2000)  # 协议 v2 验证用户（seed=2026）
        user_list = ev["users"].astype(np.int64)
        pos_mat = ev["positive"]
        targets_by_user = {}
        for k, u in enumerate(user_list):
            u = int(u)
            cols = pos_mat.indices[pos_mat.indptr[k]: pos_mat.indptr[k + 1]]
            targets_by_user[u] = [int(c) for c in cols[: args.max_pos]]
    print(f"split={args.split} users={len(user_list)} {time.perf_counter() - T0:.0f}s",
          flush=True)

    # ---- L1 分数（与 benchmark/评测完全同一公式与冻结系数）----
    sel = json.loads(Path("docs/benchmark_v2_selection.json").read_text())["selection"]
    z = np.load("outputs/graph_runs/lightgcn-s2028/factors.npz")
    # seen 掩码用 train 全量（含 LOO target——负例选择视角里 target 未读这件事不让 L1 知道）
    seen_full = all_inter.tocsr()

    item_prof = json.loads((OUTP / "item_profiles.json").read_text())
    up_file = {"train": "train_user_profiles.json", "val": "valid_v2_user_profiles.json"}[args.split]
    user_prof = json.loads((OUTP / up_file).read_text())
    meta_title = {}
    for line in (PROC / "book_text.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            meta_title[parts[0]] = parts[1]
    books = (PROC / "books.txt").read_text(encoding="utf-8").split()
    ptr, items_full, _r = user_hist(data)

    def opt_text(it):
        p = item_prof.get(str(int(it)))
        if p:
            return p
        return meta_title.get(books[int(it)], books[int(it)])

    B = 2048
    rng = np.random.default_rng(args.seed)
    n_fallback = written = 0
    with open(args.out, "w", encoding="utf-8") as fh:
        for start in range(0, len(user_list), B):
            uids = user_list[start: start + B]
            cf = cf_scores(positive, positive, uids, args.device)
            graph = latent_scores(z["users"], z["items"], uids, args.device)
            if not isinstance(graph, np.ndarray):
                graph = graph.cpu().numpy()
            if not isinstance(cf, np.ndarray):
                cf = cf.cpu().numpy()
            aspect = (features["weights"][uids] @ quality.T).astype(np.float32)
            # 逐用户缩放（scaled 需要 ev，这里手动实现目录内标准化）
            scores = np.zeros((len(uids), ni), dtype=np.float32)
            eligible = np.zeros(ni, dtype=bool)
            eligible[pool] = True

            def zrow(row, mask):
                v = row.astype(np.float64)
                m = v[mask].mean()
                sd = v[mask].std()
                out = np.zeros_like(v, dtype=np.float32)
                out[mask] = ((v - m) / max(sd, 1e-8))[mask]
                return out

            for k, u in enumerate(uids):
                u = int(u)
                cols = seen_full.indices[seen_full.indptr[u]: seen_full.indptr[u + 1]]
                mask = eligible.copy()
                mask[cols] = False  # 目录内标准化 + 已读屏蔽（与 scaled/top_catalog 同口径）
                cfz = zrow(cf[k], mask)
                gz = zrow(graph[k], mask)
                scores[k] = gz + sel["Graph-hybrid"]["cf_weight"] * cfz \
                    + sel["Graph-hybrid"]["beta"] * aspect[k]
                scores[k, cols] = -np.inf
            scores[:, ~eligible] = -np.inf
            top = np.argsort(-scores, axis=1, kind="stable")[:, : args.topk]

            for k, u in enumerate(uids):
                u = int(u)
                up = user_prof.get(str(u))
                if not up:
                    continue
                seen = set(int(x) for x in items_full[ptr[u]: ptr[u + 1]])
                cands = [int(x) for x in top[k] if np.isfinite(scores[k, x])]
                seen_mask = np.isin(pool, list(seen))
                cand_rand = pool[~seen_mask]
                for target in targets_by_user.get(u, []):
                    hard = [x for x in cands if x != target and x not in seen]
                    hard_pool = hard if len(hard) >= args.n_hard else cands
                    picked = list(rng.choice(hard_pool,
                                             size=min(args.n_hard, len(hard_pool)),
                                             replace=False))
                    cand_rand_t = [x for x in cand_rand.tolist()
                                   if x != target and x not in picked]
                    r_pick = list(rng.choice(cand_rand_t,
                                             size=min(args.n_random, len(cand_rand_t)),
                                             replace=False))
                    tp = opt_text(target)
                    for neg in picked + r_pick:
                        nt = opt_text(int(neg))
                        if rng.random() < 0.5:
                            opts, ans = [{"id": "A", "criterion": tp},
                                         {"id": "B", "criterion": nt}], 0
                        else:
                            opts, ans = [{"id": "A", "criterion": nt},
                                         {"id": "B", "criterion": tp}], 1
                        fh.write(json.dumps({"user": u, "target": target, "neg": int(neg),
                                             "type": "choice", "state": up,
                                             "instructions": INSTRUCTIONS,
                                             "options": opts, "answer": ans},
                                            ensure_ascii=False) + "\n")
                        written += 1
            if (start // B) % 2 == 0:
                print(f"  {start + len(uids)}/{len(user_list)} written={written} "
                      f"{time.perf_counter() - T0:.0f}s", flush=True)
    print(f"saved {args.out}: {written} pairs {time.perf_counter() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
