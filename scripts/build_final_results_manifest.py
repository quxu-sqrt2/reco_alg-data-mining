"""Build the authoritative final-result manifest with hashes and metric summaries."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from l2_evaluation_results import validate_full_test

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = {
    "legacy_l1_results": "docs/benchmark_v2_results.json",
    "legacy_l1_selection": "docs/benchmark_v2_selection.json",
    "legacy_l1_environment": "docs/benchmark_v2_environment.json",
    "legacy_l1_feature_audit": "docs/benchmark_v2_feature_audit.json",
    "l2_hybrid": "docs/results/benchmark_v2_l2_15r178_hybrid.json",
    "l2_ensemble": "docs/results/benchmark_v2_l2_15r178_ensemble.json",
    "formal_report": "docs/05-图推荐与严格评测.md",
    "results_index": "docs/results/README.md",
    "demo_catalog": "demo_goodreads/catalog.json",
}


def build_manifest(root=ROOT):
    root = Path(root)
    modes = {}
    for mode in ("hybrid", "ensemble"):
        path = root / ARTIFACTS[f"l2_{mode}"]
        result = validate_full_test(json.loads(path.read_text(encoding="utf-8")), mode)
        modes[mode] = {
            "l1": result["l1"], "l2": result["l2"], "paired_ndcg@10": result["paired_ndcg@10"],
            "selected_rounds_ndcg@10": {str(row["round"]): row["ndcg@10"]
                                        for row in result["round_metrics"] if row["round"] in (3, 5, 15)},
            "shards": result["shards"],
        }
    return {
        "schema_version": 1,
        "date": "2026-11-30",
        "protocol": {
            "name": "Goodreads protocol v2", "split": "test", "users": 6000,
            "catalog": 23551, "user_sample_seed": 2026, "l2_seed": 0,
            "topk": 30, "schedule": {"type": "network", "rounds": 15, "comparisons_per_user": 178},
            "ab_seed_policy": "per-user SeedSequence([seed, user_id])",
            "adapter": "stage-3", "aggregation": "strict complete user shards",
            "l1_source": "recomputed from existing frozen scores during the 15/178 rerun; historical top-K not reused",
        },
        "summary": modes,
        "files": [{"role": role, "path": path,
                   "sha256": hashlib.sha256((root / path).read_bytes()).hexdigest()}
                  for role, path in ARTIFACTS.items()],
        "interpretation": {
            "hybrid": "paired NDCG improvement is significant because its CI excludes zero",
            "ensemble": "point estimate improves but CI includes zero; do not claim significance",
            "legacy": "historical L1 tables and 10-round / 107-comparison L2 results are not current",
        },
    }


def main():
    manifest = build_manifest()
    out = ROOT / "docs/results/manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} with {len(manifest['files'])} hashed artifacts")


if __name__ == "__main__":
    main()
