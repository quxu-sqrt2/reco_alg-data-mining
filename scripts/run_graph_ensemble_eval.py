"""图集成 + 混合重调 + 协议 v2 正式评测（消融阶梯）。

阶梯（全部 paired bootstrap vs ItemCF-positive）：
  ItemCF-positive → 上游 lightgcn-s2028（参照）→ d128x3 各种子 → 种子集成 GraphEns
  → GraphEns + ItemCF + aspect 混合（验证集重调权重）

    PYTHONPATH=src:scripts:../reco-recall/scripts:../reco_alg-data-mining/startlux_service \\
      python scripts/run_graph_ensemble_eval.py --device cuda
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

PROC = Path("data/processed_goodreads")
T0 = time.perf_counter()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--runs", nargs="+",
                    default=["lgcn-d128x3", "lgcn-d128x3-s2027", "lgcn-d128x3-s2028",
                             "lgcn-d128x3-s2029", "lgcn-d128x3-s2030"])
    ap.add_argument("--ref-run", default="lightgcn-s2028")
    ap.add_argument("--valid-users", type=int, default=2000)
    ap.add_argument("--test-users", type=int, default=6000)
    ap.add_argument("--out", default="outputs/graph_ensemble_results.json")
    args = ap.parse_args()

    from recommender.goodreads import load_goodreads
    from recommender.ranking import (catalog_eval, interactions, paired_bootstrap,
                                     ranking_metrics, top_catalog)
    from run_goodreads_benchmark import cf_scores, scaled, latent_scores

    data = load_goodreads(str(PROC / "goodreads.npz"))
    positive = interactions(data, 4)
    features = np.load(PROC / "aspect_features.npz")
    quality = (features["pos"] - features["neg"]) / (features["pos"] + features["neg"] + 3)
    device = args.device

    runs = {}
    for name in args.runs + [args.ref_run]:
        z = np.load(f"outputs/graph_runs/{name}/factors.npz")
        runs[name] = (z["users"], z["items"])
    print(f"runs loaded: {list(runs)} {time.perf_counter() - T0:.0f}s", flush=True)

    results = {}
    for split, cap in (("valid", args.valid_users), ("test", args.test_users)):
        ev = catalog_eval(data, split, cap=cap)
        users = ev["users"]
        cf = cf_scores(positive, positive, users, device)
        cfz = scaled(cf, ev, device)
        aspect = (features["weights"][users] @ quality.T).astype(np.float32)
        import torch
        if device == "cuda":
            aspect = torch.as_tensor(aspect, device=device)

        # 各种子 + 参照的 z 分数
        zscores = {}
        for name, (uf, itf) in runs.items():
            g = scaled(latent_scores(uf, itf, users, device), ev, device)
            zscores[name] = g
        # 集成 = 各种子 z 分数平均
        seed_names = [n for n in args.runs if n in zscores]
        ens = sum(zscores[n] for n in seed_names) / len(seed_names)

        def evaluate(scores, k=200):
            top = top_catalog(scores, ev, k=k, device=device)
            return ranking_metrics(top, ev)

        row = {}
        row["ItemCF-positive"] = evaluate(cf)[0]
        row[f"ref-{args.ref_run}"] = evaluate(zscores[args.ref_run])[0]
        for n in seed_names:
            row[n] = evaluate(zscores[n])[0]
        row["GraphEns(mean-z)"] = evaluate(ens)[0]

        # 混合重调（仅 valid 选参，test 冻结）
        if split == "valid":
            best, best_cfg = -1, None
            for w in (0, 0.25, 0.5, 1, 2):
                for b in (0, 0.1, 0.3, 0.6):
                    m, _ = evaluate(ens + w * cfz + b * aspect, k=20)
                    if m["ndcg@10"] > best:
                        best, best_cfg = m["ndcg@10"], {"cf_weight": w, "beta": b}
            results["hybrid_selection"] = best_cfg
            print(f"valid 混合最优: {best_cfg} ndcg@10={best:.5f}", flush=True)
        cfg = results.get("hybrid_selection", {"cf_weight": 1, "beta": 0.6})
        row["GraphEns-hybrid"] = evaluate(ens + cfg["cf_weight"] * cfz + cfg["beta"] * aspect)[0]

        # paired bootstrap vs ItemCF 与 vs 参照
        per_user = {}
        for name, scores in [("ItemCF-positive", cf), (f"ref-{args.ref_run}", zscores[args.ref_run]),
                             ("GraphEns", ens),
                             ("GraphEns-hybrid", ens + cfg["cf_weight"] * cfz + cfg["beta"] * aspect)]:
            top = top_catalog(scores, ev, k=200, device=device)
            _, pu = ranking_metrics(top, ev)
            per_user[name] = pu
        boot = {}
        for name in ("GraphEns", "GraphEns-hybrid"):
            boot[f"{name} vs ItemCF"] = paired_bootstrap(
                per_user[name]["ndcg@10"], per_user["ItemCF-positive"]["ndcg@10"])
            boot[f"{name} vs ref"] = paired_bootstrap(
                per_user[name]["ndcg@10"], per_user[f"ref-{args.ref_run}"]["ndcg@10"])
        results[split] = {"metrics": row, "bootstrap": boot, "users": len(users)}
        print(f"[{split}] " + " | ".join(
            f"{k}: {v['ndcg@10']:.5f}" for k, v in row.items()), flush=True)
        for k, v in boot.items():
            print(f"  {k}: Δ{v['delta']:+.5f} CI{[round(x, 5) for x in v['ci95']]}", flush=True)

    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"saved {args.out} {time.perf_counter() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
