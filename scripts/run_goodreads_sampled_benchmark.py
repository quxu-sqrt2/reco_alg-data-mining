"""Evaluate trained graph methods on protocol 1; freeze choices on valid first.

Reuse the full-catalog scoring/calibration functions from benchmark v2. Only the
evaluation candidates change: 99 random unread books, one high-rated target,
and up to three held-out low-rated books. No target enters the scorer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recommender.goodreads import build_eval, load_goodreads
from recommender.ranking import interactions, paired_bootstrap
from recommender.sampled import candidate_matrix, sampled_metrics
from run_goodreads_benchmark import cf_scores, latent_scores, scaled


def digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def score_candidates(data, features, runs, ev, batch_size=128, device="cpu"):
    """Predict using train, known history and candidate IDs, without target IDs.

    All fusion components are calibrated over the same full eligible catalog as
    v2, not the label-constructed sample. Batch to avoid retaining catalog-sized
    score matrices for every model and every evaluation user.
    """
    positive = interactions(data, 4)
    low = interactions(data, rating_min=1, rating_max=2)
    all_inter = interactions(data)
    seen = all_inter.copy()
    if ev["split"] == "test":
        from scipy.sparse import csr_matrix
        va = data["valid"]
        seen = seen + csr_matrix((np.ones(len(va["user"])), (va["user"], va["item"])),
                                shape=seen.shape)
    counts = np.asarray(all_inter.sum(axis=0)).ravel()
    catalog = np.flatnonzero(counts)
    items, valid = candidate_matrix(ev)
    shape = items.shape
    scores = {name: np.zeros(shape, np.float32) for name in
              ["Popularity", "ItemCF-positive", "ItemCF-all", "Shared-B",
               "Penalty", "Gated-penalty", "Aspect"] + list(runs)}
    quality = (features["pos"] - features["neg"]) / (features["pos"] + features["neg"] + 3)
    for start in range(0, len(items), batch_size):
        stop = min(start + batch_size, len(items))
        users = ev["users"][start:stop]
        ids, mask = items[start:stop], valid[start:stop]
        history = {"pool": catalog, "seen": seen[users]}

        def collect(name, values):
            if not isinstance(values, np.ndarray):
                values = values.cpu().numpy()
            sampled = np.take_along_axis(values, ids, axis=1)
            scores[name][start:stop] = np.where(mask, sampled, 0)

        collect("Popularity", np.broadcast_to(counts, (len(users), len(counts))))
        for name, profile, representation, normalize in (
            ("ItemCF-positive", positive, positive, True),
            ("ItemCF-all", all_inter, all_inter, False),
            ("Shared-B", positive, all_inter, True),
            ("Penalty", low, all_inter, True),
        ):
            values = cf_scores(profile, representation, users, device)
            if name == "Penalty":
                low_count = np.asarray(low[users].sum(axis=1)).ravel()
                values /= np.maximum(low_count[:, None], 1)
            if normalize:
                values = scaled(values, history, device)
            collect(name, values)
        gate = np.asarray(low[users].sum(axis=1)).ravel()
        gate = gate / (gate + 3)
        scores["Gated-penalty"][start:stop] = scores["Penalty"][start:stop] * gate[:, None]
        collect("Aspect", (features["weights"][users] @ quality.T).astype(np.float32))
        for name, (user_factors, item_factors) in runs.items():
            values = latent_scores(user_factors, item_factors, users, device)
            collect(name, scaled(values, history, device))
        print(f"{ev['split']}: scored {stop}/{len(items)} users", flush=True)
    return scores


def choose_sampled(grid, scorer, ev):
    rows = []
    for config in grid:
        result = sampled_metrics(scorer(config), ev)[0]
        rows.append({"config": config, "ndcg@10": result["ndcg@10"],
                     "observed-low-hit@10": result["observed-low-hit@10"]})
    return max(rows, key=lambda row: row["ndcg@10"])["config"], rows


def hybrid_scores(scores, graph, config):
    return (scores[graph] + config["cf_weight"] * scores["ItemCF-positive"]
            + config["beta"] * scores["Aspect"])


def select_methods(scores, ev, ensemble_runs):
    graph_names = [name for name in scores if name.startswith("lightgcn") or name.startswith("lgcn")]
    run_metrics = {name: sampled_metrics(scores[name], ev)[0]["ndcg@10"] for name in graph_names}
    selection = {"graph_run": max(run_metrics, key=run_metrics.get),
                 "run_valid_scores": run_metrics, "ensemble_runs": ensemble_runs}
    grids = {}
    selection["Shared-fusion"], grids["Shared-fusion"] = choose_sampled(
        [{"alpha": a, "beta": b} for a in (0, .05, .1, .2) for b in (0, .1, .3, .6)],
        lambda c: scores["Shared-B"] - c["alpha"] * scores["Gated-penalty"]
        + c["beta"] * scores["Aspect"], ev)
    grid = [{"cf_weight": w, "beta": b} for w in (0, .25, .5, 1, 2) for b in (0, .1, .3, .6)]
    selection["Graph-hybrid"], grids["Graph-hybrid"] = choose_sampled(
        grid, lambda c: hybrid_scores(scores, selection["graph_run"], c), ev)
    selection["Graph-aspect"], grids["Graph-aspect"] = choose_sampled(
        [{"beta": b} for b in (0, .1, .3, .6)],
        lambda c: scores[selection["graph_run"]] + c["beta"] * scores["Aspect"], ev)
    scores["GraphEns"] = np.mean([scores[name] for name in ensemble_runs], axis=0)
    selection["GraphEns-hybrid"], grids["GraphEns-hybrid"] = choose_sampled(
        grid, lambda c: hybrid_scores(scores, "GraphEns", c), ev)
    base = sampled_metrics(scores["GraphEns"], ev)[0]["ndcg@10"]
    rows = []
    for alpha in (0, .1, .2, .3, .5, .8):
        metrics = sampled_metrics(scores["GraphEns"] - alpha * scores["Penalty"], ev)[0]
        rows.append({"alpha": alpha, "ndcg@10": metrics["ndcg@10"],
                     "observed-low-hit@10": metrics["observed-low-hit@10"]})
    eligible = [row for row in rows if row["ndcg@10"] >= base * .98]
    best = min(eligible, key=lambda row: (row["observed-low-hit@10"], -row["ndcg@10"], row["alpha"]))
    selection["GraphEns-lowpen"] = {"alpha": best["alpha"], "max_valid_ndcg_drop": .02}
    grids["GraphEns-lowpen"] = rows
    return selection, grids


def method_scores(scores, selection):
    methods = {name: value for name, value in scores.items()
               if name not in ("Penalty", "Gated-penalty", "Aspect")}
    methods["GraphEns"] = np.mean([scores[name] for name in selection["ensemble_runs"]], axis=0)
    c = selection["Shared-fusion"]
    methods["Shared-fusion"] = scores["Shared-B"] - c["alpha"] * scores["Gated-penalty"] + c["beta"] * scores["Aspect"]
    graph = selection["graph_run"]
    methods["Graph-aspect"] = scores[graph] + selection["Graph-aspect"]["beta"] * scores["Aspect"]
    methods["Graph-hybrid"] = hybrid_scores(scores, graph, selection["Graph-hybrid"])
    methods["Graph-hybrid-no-aspect"] = scores[graph] + selection["Graph-hybrid"]["cf_weight"] * scores["ItemCF-positive"]
    c = selection["GraphEns-hybrid"]
    methods["GraphEns-hybrid"] = methods["GraphEns"] + c["cf_weight"] * scores["ItemCF-positive"] + c["beta"] * scores["Aspect"]
    methods["GraphEns-lowpen"] = methods["GraphEns"] - selection["GraphEns-lowpen"]["alpha"] * scores["Penalty"]
    return methods


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed_goodreads/goodreads.npz")
    ap.add_argument("--features", default="data/processed_goodreads/aspect_features.npz")
    ap.add_argument("--runs", default="outputs/graph_runs")
    ap.add_argument("--ensemble-runs", nargs="+", help="Explicit ensemble members; otherwise use frozen members or the three original seeds")
    ap.add_argument("--valid-users", type=int, default=2000)
    ap.add_argument("--test-users", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-item-count", type=int, default=20)
    ap.add_argument("--n-neg", type=int, default=99)
    ap.add_argument("--max-low-per-user", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--out", default="outputs/benchmark_v1_graph")
    ap.add_argument("--selection", help="Reuse this frozen validation JSON and evaluate test only")
    args = ap.parse_args()
    frozen = json.loads(Path(args.selection).read_text(encoding="utf-8")) if args.selection else None
    args.ensemble_runs = args.ensemble_runs or (frozen["provenance"]["ensemble_runs"] if frozen else
                                               ["lightgcn-s2026", "lightgcn-s2027", "lightgcn-s2028"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_goodreads(args.data)
    with np.load(args.features) as f:
        features = {key: f[key] for key in ("weights", "pos", "neg")}
    factor_files = sorted(Path(args.runs).glob("*/factors.npz"))
    if frozen:
        # Newly downloaded runs must not invalidate an older frozen experiment.
        required = frozen["provenance"]["factor_sha256"]
        factor_files = [path for path in factor_files if path.parent.name in required]
    runs = {}
    for path in factor_files:
        with np.load(path) as f:
            runs[path.parent.name] = (f["users"], f["items"])
    missing = set(args.ensemble_runs) - runs.keys()
    if missing:
        raise ValueError(f"Missing ensemble factors: {sorted(missing)}")
    provenance = {"data_sha256": digest(args.data), "features_sha256": digest(args.features),
                  "factor_sha256": {p.parent.name: digest(p) for p in factor_files},
                  "sampling": {"seed": args.seed, "min_item_count": args.min_item_count,
                               "n_neg": args.n_neg, "max_low_per_user": args.max_low_per_user},
                  "ensemble_runs": args.ensemble_runs,
                  "calibration": "v2 full train catalog minus known read history; population z-score"}
    if frozen:
        if frozen["provenance"] != provenance:
            raise ValueError("Frozen selection does not match data, features, models or sampling")
    for split in (("test",) if frozen else ("valid", "test")):
        ev = build_eval(data, split=split, n_neg=args.n_neg, seed=args.seed,
                        min_item_count=args.min_item_count, max_low_per_user=args.max_low_per_user,
                        n_users_cap=args.valid_users if split == "valid" else args.test_users)
        ev["split"] = split
        if not len(ev["users"]):
            raise ValueError(f"No eligible users for {split}")
        # Remove relevance labels from the input passed to the scorer.
        scoring_ev = {key: ev[key] for key in ("users", "indptr", "items", "split")}
        scores = score_candidates(data, features, runs, scoring_ev, args.batch_size, args.device)
        if split == "valid":
            selection, grid = select_methods(scores, ev, args.ensemble_runs)
            frozen = {"selection": selection, "grid": grid, "provenance": provenance,
                      "valid_users": len(ev["users"]), "valid_users_sha256": hashlib.sha256(ev["users"].tobytes()).hexdigest()}
            (out / "validation_selection.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
            print("Validation choices frozen before test evaluation", flush=True)
            continue
        # A copied selection is also saved for test-only reproduction.
        (out / "validation_selection.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
        results, individual, recommendations = {}, {}, {}
        for name, values in method_scores(scores, frozen["selection"]).items():
            results[name], individual[name], recommendations[name] = sampled_metrics(values, ev)
            print(name, json.dumps(results[name]), flush=True)
        comparisons = {}
        pairs = [(name, "ItemCF-positive") for name in results if name != "ItemCF-positive"]
        pairs += [("Graph-hybrid", frozen["selection"]["graph_run"]),
                  ("Graph-hybrid", "Graph-hybrid-no-aspect"),
                  ("GraphEns-lowpen", "GraphEns"), ("GraphEns-hybrid", "GraphEns")]
        for left, right in pairs:
            comparisons[f"{left} vs {right}"] = {
                metric: paired_bootstrap(individual[left][metric], individual[right][metric])
                for metric in ("ndcg@10", "observed-low-hit@10")}
        report = {"protocol": f"v1 sampled: {args.n_neg} random unread + one held-out high-rating target + up to {args.max_low_per_user} observed lows",
                  "users": len(ev["users"]), "pool_size": len(ev["pool"]),
                  "candidate_count_range": [int(x) for x in (np.diff(ev["indptr"]).min(), np.diff(ev["indptr"]).max())],
                  "selection": frozen["selection"], "provenance": provenance,
                  "validation_selection_sha256": digest(out / "validation_selection.json"),
                  "results": results, "paired_bootstrap": comparisons}
        (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        arrays = {name + "__" + metric: value for name, metrics in individual.items() for metric, value in metrics.items()}
        np.savez_compressed(out / "per_user.npz", users=ev["users"], **arrays)
        np.savez_compressed(out / "recommendations.npz", users=ev["users"], **recommendations)
        lines = ["# Goodreads sampled benchmark: graph methods", "",
                 f"Test users: {len(ev['users'])}; sampled pool: {len(ev['pool'])}.",
                 "Calibration matches v2: full eligible train catalog, not sampled candidates.",
                 "Ensemble members: " + ", ".join(args.ensemble_runs), "",
                 "| Method | NDCG@10 | Recall@10 | Observed low-hit@10 | Coverage@10 |",
                 "| --- | --- | --- | --- | --- |"]
        for name, values in results.items():
            lines.append("| " + name + " | " + " | ".join(f"{values[k]:.5f}" for k in
                         ("ndcg@10", "recall@10", "observed-low-hit@10", "coverage@10")) + " |")
        lines += ["", "Choices are frozen on valid. Raw NDCG values are not comparable to v2.", "",
                  "Paired bootstrap (2,000 user resamples):", ""]
        for name, values in comparisons.items():
            lines.append(f"- {name}: {json.dumps(values)}")
        (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
