"""Validate and format authoritative repaired-network full-test L2 results."""
import json
import math
from pathlib import Path

RESULT_FILE = "docs/results/benchmark_v2_l2_15r178_ensemble.json"


def validate_full_test(result, expected_mode="ensemble"):
    if result.get("protocol") != "v2" or result.get("users") != 6000 or result.get("topk") != 30:
        raise ValueError("expected protocol-v2 full-test 6000 users and topk=30")
    if result.get("l1_mode") != expected_mode or result.get("seed") != 0:
        raise ValueError(f"expected {expected_mode} L1 with seed=0")
    schedule = result.get("schedule", {})
    if schedule != {"type": "network", "rounds": 15, "comparisons_per_user": 178}:
        raise ValueError(f"wrong L2 schedule: {schedule}")
    rounds = result.get("round_metrics", [])
    if [row.get("round") for row in rounds] != list(range(1, 16)):
        raise ValueError("round_metrics must contain every round from 1 through 15")
    if not math.isclose(rounds[-1]["ndcg@10"], result["l2"]["ndcg@10"], abs_tol=1e-12):
        raise ValueError("final L2 NDCG disagrees with round 15")
    return result


def full_test_table_rows(result, selected=(3, 5, 15)):
    validate_full_test(result)
    by_round = {row["round"]: row for row in result["round_metrics"]}
    return [{"label": f"GraphEns + L2 · {depth} 轮（协议 v2 全量 6000 人，15/178 修正版）",
             "ndcg@10": by_round[depth]["ndcg@10"]} for depth in selected]


def load_full_test_table_rows(root=Path(".")):
    path = Path(root) / RESULT_FILE
    if not path.exists():
        return []
    return full_test_table_rows(json.loads(path.read_text(encoding="utf-8")))
