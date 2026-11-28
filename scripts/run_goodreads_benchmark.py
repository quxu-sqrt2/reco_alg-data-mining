"""Freeze validation choices, then report full-catalog test metrics and paired CIs."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import diags

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recommender.goodreads import load_goodreads
from recommender.ranking import (catalog_eval, interactions, paired_bootstrap,
                                 ranking_metrics, top_catalog)


def cf_scores(positive, representation, users, device="cpu"):
    norm = np.sqrt(np.asarray(representation.sum(axis=0)).ravel())
    norm[norm == 0] = 1
    x = (representation @ diags(1 / norm)).tocsr()
    scores = np.empty((len(users), x.shape[1]), np.float32)
    if device == "cuda":
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        by_item = torch.as_tensor(x.T.toarray(), device=device).contiguous()
        for start in range(0, len(users), 512):
            ids = users[start:start + 512]
            block = torch.as_tensor(positive[ids].toarray(), device=device)
            scores[start:start + len(ids)] = (block @ by_item @ by_item.T).cpu().numpy()
        return scores
    for start in range(0, len(users), 64):
        ids = users[start:start + 64]
        scores[start:start + len(ids)] = ((positive[ids] @ x.T) @ x).toarray()
    return scores


def scaled(scores, ev, device="cpu"):
    """Standardize over eligible unseen catalog, not an answer-dependent candidate list."""
    if device == "cuda":
        import torch
        values = torch.as_tensor(scores, device=device).double()
        mask = torch.zeros(values.shape, dtype=torch.bool, device=device)
        mask[:, ev["pool"]] = True
        rows, cols = ev["seen"].nonzero()
        mask[rows, cols] = False
        count = mask.sum(dim=1, keepdim=True).clamp_min(1)
        mean = (values * mask).sum(dim=1, keepdim=True) / count
        sd = (((values - mean) * mask).square().sum(dim=1, keepdim=True) / count).sqrt()
        return ((values - mean) / sd.clamp_min(1e-8)).float()
    result = np.zeros_like(scores, dtype=np.float32)
    for start in range(0, len(scores), 128):
        block = scores[start:start + 128].copy()
        mask = np.zeros(block.shape, bool)
        mask[:, ev["pool"]] = True
        r, c = ev["seen"][start:start + len(block)].nonzero()
        mask[r, c] = False
        count = np.maximum(mask.sum(axis=1, keepdims=True), 1)
        mean = (block * mask).sum(axis=1, keepdims=True) / count
        sd = np.sqrt((((block - mean) * mask) ** 2).sum(axis=1, keepdims=True) / count)
        result[start:start + len(block)] = (block - mean) / np.maximum(sd, 1e-8)
    return result


def latent_scores(users, items, ids, device="cpu"):
    if device == "cuda":
        import torch
        return torch.as_tensor(users[ids], device=device) @ torch.as_tensor(items, device=device).T
    return users[ids] @ items.T


def choose(grid, scorer, ev, device="cpu"):
    best_value, best_config = -1, None
    rows = []
    for config in grid:
        metrics, _ = ranking_metrics(top_catalog(scorer(config), ev, k=20, device=device), ev)
        rows.append({"config": config, "ndcg@10": metrics["ndcg@10"]})
        print("validation", json.dumps(rows[-1]), flush=True)
        if metrics["ndcg@10"] > best_value:
            best_value, best_config = metrics["ndcg@10"], config
    return best_config, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed_goodreads/goodreads.npz")
    ap.add_argument("--features", default="data/processed_goodreads/aspect_features.npz")
    ap.add_argument("--runs", default="outputs/graph_runs")
    ap.add_argument("--out", default="outputs/benchmark_v2")
    ap.add_argument("--valid-users", type=int, default=2000)
    ap.add_argument("--test-users", type=int, default=6000)
    ap.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    ap.add_argument("--selection", help="Reuse a frozen validation JSON; evaluate test only")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_goodreads(args.data)
    positive, low, all_interactions = interactions(data, 4), interactions(data, rating_max=2), interactions(data)
    counts = np.asarray(all_interactions.sum(axis=0)).ravel()
    features = np.load(args.features)
    quality = (features["pos"] - features["neg"]) / (features["pos"] + features["neg"] + 3)
    runs = {}
    for folder in sorted(Path(args.runs).glob("*/training.json")):
        meta = json.loads(folder.read_text())
        z = np.load(folder.parent / "factors.npz")
        runs[folder.parent.name] = {"users": z["users"], "items": z["items"], "training": meta}
    if not runs:
        raise ValueError("No trained runs found")
    selection, validation_grid = {}, {}
    if args.selection:
        frozen = Path(args.selection).read_text(encoding="utf-8")
        saved = json.loads(frozen)
        selection, validation_grid = saved["selection"], saved["grid"]
        if Path(args.selection).resolve() != (out / "validation_selection.json").resolve():
            (out / "validation_selection.json").write_text(frozen, encoding="utf-8")
    results, per_user, recommendations = {}, {}, {}
    for split in (("test",) if args.selection else ("valid", "test")):
        ev = catalog_eval(data, split, cap=args.valid_users if split == "valid" else args.test_users)
        users = ev["users"]
        print(f"scoring {split}: {len(users)} users, {len(ev['pool'])} catalog items", flush=True)
        cf = cf_scores(positive, positive, users, args.device)
        print("ItemCF scores ready", flush=True)
        shared = cf_scores(positive, all_interactions, users, args.device)
        print("Shared scores ready", flush=True)
        penalty = cf_scores(low, all_interactions, users, args.device)
        print("Penalty scores ready", flush=True)
        low_count = np.asarray(low[users].sum(axis=1)).ravel()
        penalty /= np.maximum(low_count[:, None], 1)
        aspect = (features["weights"][users] @ quality.T).astype(np.float32)
        cfz, sharedz, dz = [scaled(s, ev, args.device) for s in (cf, shared, penalty)]
        print("Catalog calibration ready", flush=True)
        # Confidence gate keeps one observed dislike from forcing a large penalty.
        gate = (low_count / (low_count + 3))[:, None]
        if args.device == "cuda":
            import torch
            aspect = torch.as_tensor(aspect, device=args.device)
            gate = torch.as_tensor(gate, device=args.device)
        dz *= gate
        model_scores = {"Popularity": np.broadcast_to(counts, cf.shape),
                        "ItemCF-positive": cf, "Shared-B": shared}
        original_grid = [{"alpha": a, "beta": b} for a in (0, .05, .1, .2) for b in (0, .1, .3, .6)]
        old_scorer = lambda c: sharedz - c["alpha"] * dz + c["beta"] * aspect
        if split == "valid":
            selection["Shared-fusion"], validation_grid["Shared-fusion"] = choose(original_grid, old_scorer, ev, args.device)
        model_scores["Shared-fusion"] = old_scorer(selection["Shared-fusion"])
        factor_scores = {}
        for name, run in runs.items():
            factor_scores[name] = latent_scores(run["users"], run["items"], users, args.device)
            model_scores[name] = factor_scores[name]
        # Pick architecture / seed by validation only. Other seeds remain robustness runs.
        if split == "valid":
            valid_scores = {name: ranking_metrics(top_catalog(score, ev, k=20, device=args.device), ev)[0]["ndcg@10"]
                            for name, score in factor_scores.items()}
            selection["graph_run"] = max((n for n in valid_scores if n.startswith("lightgcn")), key=valid_scores.get)
            selection["run_valid_scores"] = valid_scores
        graph = scaled(factor_scores[selection["graph_run"]], ev, args.device)
        fusion_grid = [{"cf_weight": w, "beta": b} for w in (0, .25, .5, 1, 2) for b in (0, .1, .3, .6)]
        hybrid_scorer = lambda c: graph + c["cf_weight"] * cfz + c["beta"] * aspect
        if split == "valid":
            selection["Graph-hybrid"], validation_grid["Graph-hybrid"] = choose(fusion_grid, hybrid_scorer, ev, args.device)
            selection["Graph-aspect"], validation_grid["Graph-aspect"] = choose(
                [{"beta": b} for b in (0, .1, .3, .6)], lambda c: graph + c["beta"] * aspect, ev, args.device)
            # Write and hash the frozen choices before any test metrics are computed.
            frozen = json.dumps({"selection": selection, "grid": validation_grid}, indent=2)
            (out / "validation_selection.json").write_text(frozen, encoding="utf-8")
        model_scores["Graph-aspect"] = graph + selection["Graph-aspect"]["beta"] * aspect
        model_scores["Graph-hybrid-no-aspect"] = graph + selection["Graph-hybrid"]["cf_weight"] * cfz
        model_scores["Graph-hybrid"] = hybrid_scorer(selection["Graph-hybrid"])
        if split == "valid":
            print(json.dumps(selection), flush=True)
            del model_scores, factor_scores, cf, cfz, shared, sharedz, penalty, dz, graph, aspect
            continue
        for name, score in model_scores.items():
            top = top_catalog(score, ev, device=args.device)
            summary, individual = ranking_metrics(top, ev)
            results[name], per_user[name], recommendations[name] = summary, individual, top
            print(name, json.dumps(summary), flush=True)
        comparisons = {}
        for name in results:
            if name != "ItemCF-positive":
                comparisons[name + " vs ItemCF-positive"] = paired_bootstrap(
                    per_user[name]["ndcg@10"], per_user["ItemCF-positive"]["ndcg@10"])
        selected = selection["graph_run"]
        comparisons["Graph-aspect vs selected graph"] = paired_bootstrap(
            per_user["Graph-aspect"]["ndcg@10"], per_user[selected]["ndcg@10"])
        comparisons["Graph-hybrid vs selected graph"] = paired_bootstrap(
            per_user["Graph-hybrid"]["ndcg@10"], per_user[selected]["ndcg@10"])
        comparisons["Graph-hybrid vs no-aspect"] = paired_bootstrap(
            per_user["Graph-hybrid"]["ndcg@10"], per_user["Graph-hybrid-no-aspect"]["ndcg@10"])
        history_count = all_interactions[users].getnnz(axis=1)
        group_masks = {"history<=20": history_count <= 20, "history>20": history_count > 20,
                       "train-lows=0": low_count == 0, "train-lows>=3": low_count >= 3,
                       "no-train-positive": positive[users].getnnz(axis=1) == 0}
        groups = {group: {name: {"users": int(mask.sum()), "ndcg@10": float(per_user[name]["ndcg@10"][mask].mean())}
                          for name in ("ItemCF-positive", selected, "Graph-hybrid")} for group, mask in group_masks.items() if mask.any()}
        paired_seeds = {}
        for seed in (2026, 2027, 2028):
            a, b = f"lightgcn-neg-s{seed}", f"lightgcn-s{seed}"
            if a in per_user and b in per_user:
                paired_seeds[str(seed)] = {metric: paired_bootstrap(per_user[a][metric], per_user[b][metric])
                                          for metric in ("ndcg@10", "observed-low-hit@10")}
        positive_pool = ev["positive"][:, ev["pool"]].nnz / ev["positive"].nnz
        report = {"protocol": {"split": "test", "users": len(users), "catalog": len(ev["pool"]),
                  "relevant_items": int(ev["positive"].nnz), "relevant_in_catalog_fraction": positive_pool,
                  "evaluation": "all held-out 4-5-star items; train+valid seen masked before top-K; no positive injection",
                  "training": "train only; valid selects checkpoints and fusion; no train+valid refit",
                  "low_hit": "observed test 1-2-star hits / recommendation slots; unobserved items are not known safe",
                  "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
                  "features_sha256": hashlib.sha256(Path(args.features).read_bytes()).hexdigest(),
                  "selection_sha256": hashlib.sha256((out / "validation_selection.json").read_bytes()).hexdigest()},
                  "selection": selection, "results": results, "paired_bootstrap": comparisons,
                  "groups": groups, "negative_loss_seed_comparison": paired_seeds,
                  "training": {name: run["training"] for name, run in runs.items()}}
        (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        metrics_arrays = {name + "__" + metric: values for name, metrics in per_user.items() for metric, values in metrics.items()}
        np.savez_compressed(out / "per_user.npz", users=users, **metrics_arrays)
        np.savez_compressed(out / "recommendations.npz", users=users, **recommendations)
        lines = ["# Goodreads benchmark v2", "", "Full catalog, multi-positive; choices frozen on validation.", "",
                 f"Test users: {len(users)}; catalog: {len(ev['pool'])}; relevant items: {ev['positive'].nnz}.", "",
                 "| Method | NDCG@10 | Recall@10 | Recall@20 | Recall@200 | Observed low-hit@10 | Coverage@10 |",
                 "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, metrics in results.items():
            lines.append("| " + name + " | " + " | ".join(f"{metrics[k]:.5f}" for k in
                ("ndcg@10", "recall@10", "recall@20", "recall@200", "observed-low-hit@10", "coverage@10")) + " |")
        lines += ["", "Paired bootstrap, 2,000 user resamples; 95% percentile intervals:", ""]
        for name, cmp in comparisons.items():
            lines.append(f"- {name}: delta={cmp['delta']:+.5f}, CI={cmp['ci95']}")
        lines += ["", "Fusion choices: " + json.dumps(selection), "",
                  "Old sampled-candidate scores cannot be compared numerically with this table."]
        (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
