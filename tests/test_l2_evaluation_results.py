import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from l2_evaluation_results import full_test_table_rows, validate_full_test


def result_fixture():
    rounds = [{"round": depth, "ndcg@10": depth / 1000} for depth in range(1, 16)]
    return {"protocol": "v2", "users": 6000, "topk": 30, "l1_mode": "ensemble", "seed": 0,
            "schedule": {"type": "network", "rounds": 15, "comparisons_per_user": 178},
            "round_metrics": rounds, "l2": {"ndcg@10": rounds[-1]["ndcg@10"]}}


def test_full_test_rows_use_exact_repaired_round_metrics():
    rows = full_test_table_rows(result_fixture())
    assert [row["ndcg@10"] for row in rows] == [.003, .005, .015]
    assert all("15/178 修正版" in row["label"] for row in rows)


def test_publication_rejects_legacy_schedule():
    result = copy.deepcopy(result_fixture())
    result["schedule"].update(rounds=10, comparisons_per_user=107)
    with pytest.raises(ValueError, match="wrong L2 schedule"):
        validate_full_test(result)


def test_publication_rejects_missing_rounds():
    result = copy.deepcopy(result_fixture())
    result["round_metrics"] = result["round_metrics"][:5]
    with pytest.raises(ValueError, match="every round"):
        validate_full_test(result)
