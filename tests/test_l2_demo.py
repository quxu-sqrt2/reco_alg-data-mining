"""Verify the demo reranker sorts candidates without target-dependent scoring."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from goodreads_l2_inference import batcher_rounds, evaluation_rounds, rerank


class NumericPreference:
    def probabilities(self, requests, batch_size):
        return np.array([.9 if float(a) > float(b) else .1 for _, a, b in requests])


@pytest.mark.parametrize("size", [2, 3, 5, 10, 20, 30, 32, 33])
def test_network_sorts_real_candidates_with_padding(size):
    rng = np.random.default_rng(size)
    candidates = np.array([rng.permutation(size) for _ in range(4)])
    ranked, trace = rerank(NumericPreference(), candidates, ["train only"] * 4,
                           {i: str(i) for i in range(size)})
    np.testing.assert_array_equal(ranked, np.tile(np.arange(size)[::-1], (4, 1)))
    assert trace
    for pairs in batcher_rounds(size):
        positions = [i for pair in pairs for i in pair]
        assert len(positions) == len(set(positions))


def test_evaluation_demo_schedule_is_fifteen_rounds_and_178_pairs():
    rounds = evaluation_rounds(30)
    assert len(rounds) == 15
    assert sum(map(len, rounds)) == 178
    assert [len(row) for row in rounds] == [15, 14, 14, 10, 9, 11, 11, 8, 12, 13, 13, 8, 12, 14, 14]
    assert sum(map(len, rounds[:5])) == 62
    for row in rounds:
        positions = [i for pair in row for i in pair]
        assert len(positions) == len(set(positions))


def test_ab_position_bias_cancels_and_ties_keep_current_order():
    class AlwaysA:
        def probabilities(self, requests, batch_size):
            return np.full(len(requests), .9)

    candidates = np.array([[5, 1, 9, 2, 3]])
    ranked, trace = rerank(AlwaysA(), candidates, ["train only"], {i: str(i) for i in candidates[0]})
    np.testing.assert_array_equal(ranked, candidates)
    assert all(abs(t["p_a"] - .5) < 1e-12 for t in trace)
