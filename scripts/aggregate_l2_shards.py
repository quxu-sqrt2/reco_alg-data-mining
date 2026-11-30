"""Strictly aggregate complete user shards from the repaired 15/178 L2 evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from recommender.ranking import paired_bootstrap

MEAN_KEYS = ("recall@10", "ndcg@10", "recall@20", "ndcg@20", "recall@200",
             "observed-low-hit@10")
SCHEDULE = {"type": "network", "rounds": 15, "comparisons_per_user": 178}


def _coverage(top10_parts, catalog_items):
    items = {int(item) for top10 in top10_parts for row in top10 for item in row if item >= 0}
    return len(items) / catalog_items


def _summary(shards, key, round_index=None):
    total = sum(shard["users"] for shard in shards)
    if round_index is None:
        sources = [shard[key] for shard in shards]
        top10_parts = [shard[f"{key}_top10"] for shard in shards]
    else:
        sources = [shard["round_metrics"][round_index] for shard in shards]
        top10_parts = [shard["round_top10"][round_index] for shard in shards]
    result = {metric: float(sum(source[metric] * shard["users"]
                                for source, shard in zip(sources, shards)) / total)
              for metric in MEAN_KEYS}
    result["coverage@10"] = _coverage(top10_parts, shards[0]["catalog_items"])
    result["users"] = total
    if round_index is not None:
        result = {"round": round_index + 1, **result}
    return result


def aggregate(shards, expected_mode, expected_users=6000):
    if not shards:
        raise ValueError("no shards")
    shards = sorted(shards, key=lambda shard: shard["user_offset"])
    expected_offset = 0
    user_ids = []
    for shard in shards:
        if shard["protocol"] != "v2" or shard["topk"] != 30 or shard["schedule"] != SCHEDULE:
            raise ValueError("shard protocol or schedule mismatch")
        if shard["l1_mode"] != expected_mode or shard["seed"] != 0:
            raise ValueError("shard L1 mode or seed mismatch")
        if shard["user_offset"] != expected_offset:
            raise ValueError(f"user shards are not contiguous at {expected_offset}")
        if len(shard["round_metrics"]) != 15 or len(shard["round_top10"]) != 15:
            raise ValueError("every shard must complete all 15 rounds")
        if len(shard["user_ids"]) != shard["users"]:
            raise ValueError("user_ids length mismatch")
        expected_offset += shard["users"]
        user_ids.extend(shard["user_ids"])
    if expected_offset != expected_users or len(set(user_ids)) != expected_users:
        raise ValueError(f"expected exactly {expected_users} unique users")
    for field in ("options_source", "adapter", "selection", "catalog_items", "ab_seed_policy"):
        if any(shard[field] != shards[0][field] for shard in shards[1:]):
            raise ValueError(f"shard {field} mismatch")
    per_user_l1 = np.concatenate([shard["per_user_ndcg"]["l1"] for shard in shards])
    per_user_l2 = np.concatenate([shard["per_user_ndcg"]["l2"] for shard in shards])
    return {
        "protocol": "v2", "users": expected_users, "topk": 30,
        "options_source": shards[0]["options_source"], "adapter": shards[0]["adapter"],
        "l1_mode": expected_mode, "seed": 0, "schedule": SCHEDULE,
        "ab_seed_policy": "per-user SeedSequence([seed, user_id])",
        "l1": _summary(shards, "l1"), "l2": _summary(shards, "l2"),
        "paired_ndcg@10": paired_bootstrap(per_user_l2, per_user_l1),
        "user_profile_fallbacks": sum(shard["user_profile_fallbacks"] for shard in shards),
        "round_metrics": [_summary(shards, "l2", index) for index in range(15)],
        "selection": shards[0]["selection"],
        "shards": [{"user_offset": shard["user_offset"], "users": shard["users"],
                    "pairs_chunk": shard["pairs_chunk"]} for shard in shards],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["hybrid", "ensemble"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expected-users", type=int, default=6000)
    ap.add_argument("shards", nargs="+")
    args = ap.parse_args()
    shards = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.shards]
    result = aggregate(shards, args.mode, expected_users=args.expected_users)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": args.out, "l1_ndcg@10": result["l1"]["ndcg@10"],
                      "l2_ndcg@10": result["l2"]["ndcg@10"],
                      "paired": result["paired_ndcg@10"], "shards": len(shards)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
