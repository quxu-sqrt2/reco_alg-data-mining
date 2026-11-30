import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from aggregate_l2_shards import MEAN_KEYS, SCHEDULE, aggregate


def shard(offset, user_id, ndcg, items):
    summary = {key: ndcg for key in MEAN_KEYS}
    summary.update({"coverage@10": 0.0, "users": 1})
    return {
        "protocol": "v2", "users": 1, "topk": 30, "options_source": "profile",
        "adapter": "s3", "l1_mode": "hybrid", "seed": 0, "schedule": SCHEDULE,
        "ab_seed_policy": "per-user SeedSequence([seed, user_id])",
        "user_offset": offset, "pairs_chunk": 128, "user_ids": [user_id],
        "catalog_items": 10, "selection": {"frozen": True}, "user_profile_fallbacks": 0,
        "l1": dict(summary), "l2": dict(summary), "l1_top10": [items], "l2_top10": [items],
        "per_user_ndcg": {"l1": [ndcg - .01], "l2": [ndcg]},
        "round_metrics": [{"round": depth, **summary} for depth in range(1, 16)],
        "round_top10": [[items] for _ in range(15)],
    }


def test_aggregate_recomputes_means_coverage_and_bootstrap():
    result = aggregate([shard(1, 20, .4, [2, 3]), shard(0, 10, .2, [0, 1])],
                       "hybrid", expected_users=2)
    assert result["users"] == 2
    assert result["l2"]["ndcg@10"] == pytest.approx(.3)
    assert result["l2"]["coverage@10"] == pytest.approx(.4)
    assert len(result["round_metrics"]) == 15
    assert result["round_metrics"][0]["coverage@10"] == pytest.approx(.4)
    assert result["paired_ndcg@10"]["delta"] == pytest.approx(.01)


def test_aggregate_rejects_missing_user_range():
    with pytest.raises(ValueError, match="contiguous"):
        aggregate([shard(1, 20, .4, [2, 3])], "hybrid", expected_users=2)


def test_aggregate_rejects_legacy_schedule():
    broken = shard(0, 10, .2, [0, 1])
    broken["schedule"] = {**SCHEDULE, "rounds": 10, "comparisons_per_user": 107}
    with pytest.raises(ValueError, match="schedule mismatch"):
        aggregate([broken], "hybrid", expected_users=1)
