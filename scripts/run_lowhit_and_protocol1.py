"""低分命中优化 + 协议一口径评测（GraphEns）。

1) 低分惩罚：final = GraphEns_z − α·lowz（lowz = 用户低分书的 CF 相似度，目录内 z 化），
   α 在验证集按「NDCG 降幅 ≤2% 下 low-hit 最小」选取，test 报 NDCG/low-hit 权衡。
2) 协议一（99 随机未读 + 目标，上游 run_goodreads_main 口径）：GraphEns 与基线的
   NDCG@10/Recall@10——与协议二并列报告（同一模型，两种候选构造）。

    PYTHONPATH=src:scripts:../reco-recall/scripts:../reco_alg-data-mining/startlux_service \\
      python scripts/run_lowhit_and_protocol1.py --device cuda
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

PROC = Path("data/processed_goodreads")
T0 = time.perf_counter()
RUNS = ["lgcn-d256x2", "lgcn-d128x3", "lgcn-d128x3-s2027", "lgcn-d128x3-s2028",
        "lgcn-d128x3-s2029", "lgcn-d128x3-s2030"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--valid-users", type=int, default=2000)
    ap.add_argument("--test-users", type=int, default=6000)
    ap.add_argument("--out", default="outputs/lowhit_protocol1_results.json")
    args = ap.parse_args()

    from recommender.goodreads import load_goodreads, n_items
    from recommender.ranking import (catalog_eval, interactions, paired_bootstrap,
                                     ranking_metrics, top_catalog)
    from run_goodreads_benchmark import cf_scores, scaled, latent_scores
    from recommender.metrics import ndcg_at_k, recall_at_k

    data = load_goodreads(str(PROC / "goodreads.npz"))
    ni = n_items(data)
    positive = interactions(data, 4)
    low = interactions(data, rating_max=2)
    all_inter = interactions(data)
    features = np.load(PROC / "aspect_features.npz")
    device = args.device

    zruns = {}
    for name in RUNS:
        z = np.load(f"outputs/graph_runs/{name}/factors.npz")
        zruns[name] = (z["users"], z["items"])
    print(f"runs={len(zruns)} {time.perf_counter() - T0:.0f}s", flush=True)

    out = {}
    for split, cap in (("valid", args.valid_users), ("test", args.test_users)):
        ev = catalog_eval(data, split, cap=cap)
        users = ev["users"]
        cf = cf_scores(positive, positive, users, device)
        cfz = scaled(cf, ev, device)
        # 低分相似度：用户低分书 × 全交互 ItemCF 表示（与上游 Shared-fusion 的 D 同构）
        pen = cf_scores(low, all_inter, users, device)
        low_count = np.asarray(low[users].sum(axis=1)).ravel()
        pen = pen / np.maximum(low_count[:, None], 1)
        penz = scaled(pen, ev, device)
        ens = sum(scaled(latent_scores(zruns[n][0], zruns[n][1], users, device), ev, device)
                  for n in RUNS) / len(RUNS)

        def metrics(scores, k=200):
            top = top_catalog(scores, ev, k=k, device=device)
            return ranking_metrics(top, ev)

        base_m, base_pu = metrics(ens)
        row = {"GraphEns": base_m}
        if split == "valid":
            best_alpha, best_key = 0.0, None
            for alpha in (0.0, 0.1, 0.2, 0.3, 0.5, 0.8):
                m, _ = metrics(ens - alpha * penz, k=20)
                ndcg_drop = (base_m["ndcg@10"] - m["ndcg@10"]) / base_m["ndcg@10"]
                print(f"  α={alpha}: ndcg@10={m['ndcg@10']:.5f} (drop {ndcg_drop:+.1%}) "
                      f"low-hit={m['observed-low-hit@10']:.5f}", flush=True)
                if ndcg_drop <= 0.02 and (best_key is None
                                          or m["observed-low-hit@10"] < best_key[1]):
                    best_alpha, best_key = alpha, (m["ndcg@10"], m["observed-low-hit@10"])
            out["alpha_selection"] = best_alpha
            print(f"valid 选 α={best_alpha}", flush=True)
        alpha = out.get("alpha_selection", 0.2)
        pen_m, pen_pu = metrics(ens - alpha * penz)
        row[f"GraphEns-lowpen(α={alpha})"] = pen_m
        pop_m, _ = metrics(np.broadcast_to(
            np.asarray(all_inter.sum(axis=0)).ravel(), cf.shape).astype(np.float32))
        row["Popularity"] = pop_m
        boot = {"lowpen vs GraphEns": paired_bootstrap(
            pen_pu["ndcg@10"], base_pu["ndcg@10"])}
        out[split] = {"metrics": row, "bootstrap": boot, "alpha": alpha}
        print(f"[{split}] " + " | ".join(
            f"{k}: ndcg={v['ndcg@10']:.5f} low-hit={v['observed-low-hit@10']:.5f}"
            for k, v in row.items()), flush=True)

    # ---- 协议一：99 随机未读 + 目标（上游 run_goodreads_main 口径）----
    from recommender.goodreads import build_eval
    ev1 = build_eval(data, n_users_cap=args.test_users, seed=0, min_item_count=20)
    pool1 = ev1["pool"].astype(np.int64)
    ens1 = sum(latent_scores(zruns[n][0], zruns[n][1], ev1["users"].astype(np.int64), device)
               for n in RUNS) / len(RUNS)
    if not isinstance(ens1, np.ndarray):
        ens1 = ens1.cpu().numpy()
    cf1 = cf_scores(positive, positive, ev1["users"].astype(np.int64), device)
    if not isinstance(cf1, np.ndarray):
        cf1 = cf1.cpu().numpy()
    p1 = {}
    for name, sc in (("GraphEns", ens1), ("ItemCF-positive", cf1)):
        nd, rc = [], []
        for pos in range(len(ev1["users"])):
            cand = ev1["items"][ev1["indptr"][pos]: ev1["indptr"][pos + 1]].astype(np.int64)
            sc_c = sc[pos, cand]
            top = cand[np.argsort(-sc_c, kind="stable")[:10]]
            tgt = int(ev1["test_items"][pos])
            nd.append(ndcg_at_k(top, {tgt}, 10))
            rc.append(recall_at_k(top, {tgt}, 10))
        p1[name] = {"ndcg@10": float(np.mean(nd)), "recall@10": float(np.mean(rc))}
    out["protocol1"] = p1
    print(f"[协议一 99随机] " + " | ".join(
        f"{k}: ndcg@10={v['ndcg@10']:.4f} recall@10={v['recall@10']:.4f}"
        for k, v in p1.items()), flush=True)

    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"saved {args.out} {time.perf_counter() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
