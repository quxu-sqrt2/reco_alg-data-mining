import numpy as np

from recommender.goodreads import build_eval
from recommender.ranking import catalog_eval, ranking_metrics, top_catalog


def data():
    def split(u, i, r):
        return {"user": np.array(u), "item": np.array(i), "rating": np.array(r),
                "timestamp": np.arange(len(u))}
    return {"train": split([0, 0, 1, 1, 1, 1, 1], [0, 1, 0, 2, 3, 4, 5], [5, 1, 5, 5, 5, 5, 5]),
            "valid": split([0], [2], [5]), "test": split([0, 0, 0], [3, 4, 5], [5, 4, 1])}


def test_validation_uses_validation_labels_and_excludes_only_train():
    ev = build_eval(data(), split="valid", min_item_count=1, n_neg=99)
    assert ev["test_items"].tolist() == [2]
    cand = ev["items"]
    assert len(cand) == len(set(cand.tolist()))
    assert not {0, 1}.intersection(cand)
    other = data()
    other["test"]["rating"][:] = 1
    np.testing.assert_array_equal(ev["items"], build_eval(other, split="valid", min_item_count=1)["items"])


def test_catalog_masks_seen_before_topk_and_counts_all_positives():
    ev = catalog_eval(data(), "test")
    scores = np.array([[100, 99, 98, 5, 4, 3]], dtype=float)
    top = top_catalog(scores, ev, k=3)
    assert top.tolist() == [[3, 4, 5]]
    # Add enough columns to exercise @10, with unavailable IDs padded as -1.
    padded = np.pad(top, ((0, 0), (0, 7)), constant_values=-1)
    summary, _ = ranking_metrics(padded, ev)
    assert summary["recall@10"] == 1
    assert summary["ndcg@10"] == 1
    assert summary["observed-low-hit@10"] == 0.1


def test_missing_relevant_item_counts_as_zero_not_dropped():
    ev = catalog_eval(data(), "test")
    top = np.array([[3] + [-1] * 9])
    summary, _ = ranking_metrics(top, ev)
    assert summary["recall@10"] == 0.5
    assert 0 < summary["ndcg@10"] < 1


def test_empty_sampled_pool_does_not_loop_forever():
    ev = build_eval(data(), min_item_count=100)
    assert len(ev["users"]) == 0


def test_full_catalog_does_not_inject_out_of_catalog_positive():
    d = data()
    for key, value in (("user", 0), ("item", 6), ("rating", 5), ("timestamp", 10)):
        d["test"][key] = np.append(d["test"][key], value)
    ev = catalog_eval(d, "test")
    top = top_catalog(np.array([[100, 99, 98, 5, 4, 3, 1000]], float), ev, k=7)
    assert 6 not in top
    assert ev["positive"].getnnz() == 3
    summary, _ = ranking_metrics(np.pad(top, ((0, 0), (0, 3)), constant_values=-1), ev)
    assert summary["recall@10"] == 2 / 3


def test_topk_boundary_ties_are_deterministic_and_unique():
    ev = catalog_eval(data(), "test")
    top = top_catalog(np.ones((1, 6)), ev, k=2)
    assert top.tolist() == [[3, 4]]
