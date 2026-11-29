"""Exercise protocol-1 graph inference, label isolation and ranking semantics."""
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from recommender.goodreads import build_eval
from recommender.ranking import interactions
from recommender.sampled import candidate_matrix, sampled_metrics

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from run_goodreads_benchmark import cf_scores, latent_scores, scaled
from run_goodreads_sampled_benchmark import (choose_sampled, method_scores,
                                            score_candidates, select_methods)


def data():
    def split(u, i, r):
        return {"user": np.array(u), "item": np.array(i), "rating": np.array(r),
                "timestamp": np.arange(len(u))}
    return {"train": split([0, 0, 1, 1, 1, 1, 1, 1],
                           [0, 1, 0, 2, 3, 4, 5, 6], [5, 1, 5, 5, 5, 5, 5, 5]),
            "valid": split([0], [2], [5]),
            "test": split([0, 0, 0], [3, 4, 5], [5, 4, 1])}


def bundle(split="test"):
    d = data()
    ev = build_eval(d, split=split, min_item_count=1, n_neg=99)
    ev["split"] = split
    rng = np.random.default_rng(7)
    runs = {"lightgcn-s7": (rng.normal(size=(2, 4)).astype(np.float32),
                            rng.normal(size=(7, 4)).astype(np.float32))}
    features = {"weights": np.ones((2, 2), np.float32) / 2,
                "pos": np.arange(14, dtype=np.float32).reshape(7, 2),
                "neg": np.zeros((7, 2), np.float32)}
    return d, ev, runs, features


def test_equal_scores_do_not_promote_the_target():
    # All 12 items tie. Target 11 sorts last by ID, rather than first by label.
    ev = {"indptr": np.array([0, 12]), "items": np.arange(12),
          "test_items": np.array([11]), "neg_len": np.array([0]), "pool": np.arange(12)}
    summary, _, top = sampled_metrics(np.zeros((1, 12)), ev)
    assert summary["ndcg@10"] == 0
    assert summary["recall@10"] == 0
    assert top.tolist() == [list(range(10))]
    # Move the same target to the first candidate position: scores/rank stay the same.
    ev["items"] = np.roll(ev["items"], 1)
    assert sampled_metrics(np.zeros((1, 12)), ev)[2].tolist() == top.tolist()


def test_padding_does_not_count_as_a_recommendation_or_low_hit():
    ev = {"indptr": np.array([0, 3, 5]), "items": np.array([0, 1, 2, 1, 2]),
          "test_items": np.array([2, 2]), "neg_len": np.array([1, 0]), "pool": np.arange(3)}
    summary, _, top = sampled_metrics(np.array([[0, 1, 2], [0, 1, 999]]), ev)
    assert top.tolist() == [[2, 1, 0], [2, 1, -1]]
    assert summary["recall@10"] == 1
    assert summary["observed_low_hits"] == 1
    assert summary["observed-low-hit@10"] == .05
    assert summary["observed-low-hit@10|has-low"] == .1


def test_graph_and_cf_candidate_scores_match_full_catalog_calibration():
    d, ev, runs, features = bundle()
    scores = score_candidates(d, features, runs, ev, batch_size=1)
    items, valid = candidate_matrix(ev)
    history = interactions(d)
    seen = history + csr_matrix(([1.], ([0], [2])), shape=history.shape)
    calibration = {"pool": np.flatnonzero(history.getnnz(axis=0)), "seen": seen[ev["users"]]}
    uf, itf = runs["lightgcn-s7"]
    full = scaled(latent_scores(uf, itf, ev["users"]), calibration)
    np.testing.assert_allclose(scores["lightgcn-s7"][valid], full[np.arange(len(items))[:, None], items][valid])
    positive = interactions(d, 4)
    full_cf = scaled(cf_scores(positive, positive, ev["users"]), calibration)
    np.testing.assert_allclose(scores["ItemCF-positive"][valid], full_cf[np.arange(len(items))[:, None], items][valid])


def test_inference_does_not_read_target_ids_or_test_ratings():
    d, ev, runs, features = bundle()
    scoring_ev = {key: ev[key] for key in ("users", "indptr", "items", "split")}
    a = score_candidates(d, features, runs, scoring_ev)
    d["test"]["rating"][:] = 1
    d["test"]["timestamp"][:] = 0
    b = score_candidates(d, features, runs, scoring_ev)
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])


def test_validation_selection_and_hybrid_use_only_validation_inputs():
    d, ev, runs, features = bundle("valid")
    scores = score_candidates(d, features, runs, ev)
    selection, grid = select_methods(scores, ev, ["lightgcn-s7"])
    assert selection["graph_run"] == "lightgcn-s7"
    assert "GraphEns-lowpen" in grid
    methods = method_scores(scores, selection)
    c = selection["Graph-hybrid"]
    np.testing.assert_allclose(methods["Graph-hybrid"], scores["lightgcn-s7"]
                               + c["cf_weight"] * scores["ItemCF-positive"]
                               + c["beta"] * scores["Aspect"])
    # Test labels cannot affect either candidate construction or selected weights.
    d["test"]["rating"][:] = 1
    other = build_eval(d, split="valid", min_item_count=1, n_neg=99)
    other["split"] = "valid"
    np.testing.assert_array_equal(other["items"], ev["items"])
    selected_again, _ = select_methods(score_candidates(d, features, runs, other), other, ["lightgcn-s7"])
    assert selected_again == selection


def test_selection_can_choose_zero_weight_when_extra_signal_hurts():
    ev = {"indptr": np.array([0, 12]), "items": np.arange(12),
          "test_items": np.array([11]), "neg_len": np.array([0]), "pool": np.arange(12)}
    base = np.arange(12, dtype=float)[None, :]
    config, _ = choose_sampled([{"weight": 0}, {"weight": 1}],
                               lambda c: base * (1 - 2 * c["weight"]), ev)
    assert config == {"weight": 0}
