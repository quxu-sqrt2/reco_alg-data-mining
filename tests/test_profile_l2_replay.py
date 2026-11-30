"""Check the PR #3 replay contract, especially label-free comparison inputs."""
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replay_profile_l2_demo import metrics, pr3_rounds, profile_tiers, replay


class NumericPreference:
    def __init__(self):
        self.requests = []

    def probabilities(self, requests, batch_size):
        self.requests.extend(requests)
        return np.array([.9 if int(a) > int(b) else .1 for _, a, b in requests])


def make_case():
    return {"l2": {"user_profile": "generated taste", "n_pos": 2,
                   "candidates": [{"id": i, "profile": str(i), "relevant": i in (0, 2),
                                   "low": i == 1} for i in range(30)]}}


def test_exact_pr3_schedule():
    rounds = pr3_rounds(30)
    assert len(rounds) == 15
    assert sum(map(len, rounds)) == 178
    # The repaired base case includes position 0; four-round demos are truncations of this network.
    assert any(i == 0 or j == 0 for row in rounds for i, j in row)
    for row in rounds:
        positions = [i for pair in row for i in pair]
        assert len(positions) == len(set(positions))


def test_profile_cache_tiers_match_saved_snapshots():
    assert [tier["rounds"] for tier in profile_tiers()] == [3, 4, 10]


def test_labels_never_change_model_requests_or_rankings():
    original = make_case()
    changed = copy.deepcopy(original)
    changed["l2"]["n_pos"] = 17
    for b in changed["l2"]["candidates"]:
        b["relevant"], b["low"] = not b["relevant"], not b["low"]
    first, second = NumericPreference(), NumericPreference()
    a = replay(first, [original], 2026, 4)
    b = replay(second, [changed], 2026, 4)
    assert first.requests == second.requests
    assert a == b
    for row in a["snapshots"].values():
        assert sorted(row[0]) == list(range(30))


def test_replay_keeps_order_on_ties():
    class Tie:
        def probabilities(self, requests, batch_size):
            return np.full(len(requests), .5)

    result = replay(Tie(), [make_case()], 2026, 4)
    assert result["snapshots"]["10"] == [list(range(30))]


def test_metrics_use_all_positives_not_only_candidate_hits():
    case = make_case()
    case["l2"]["n_pos"] = 4
    m = metrics(case, list(range(30)))
    assert m["recall@10"] == .5
    assert m["observed-low-hit@10"] == .1
    expected = (1 + 1 / np.log2(4)) / sum(1 / np.log2(np.arange(2, 6)))
    np.testing.assert_allclose(m["ndcg@10"], expected)
