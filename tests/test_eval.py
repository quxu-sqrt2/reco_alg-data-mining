import numpy as np

from recommender.eval import build_eval_set, evaluate


def _data():
    """用户 3、4 只出现在训练集里，负责把测试项 11–13 撑进候选池。"""
    train = {
        "user": np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=np.int32),
        "item": np.array([0, 1, 2, 0, 3, 4, 5, 6, 7, 11, 12, 13, 11, 12, 16], dtype=np.int32),
        "rating": np.array([5, 1, 5, 5, 2, 4, 5, 4, 1, 5, 4, 5, 4, 5, 4], dtype=np.float32),
        "timestamp": np.arange(15, dtype=np.int64),
    }
    valid = {
        "user": np.array([0, 1, 2], dtype=np.int32),
        "item": np.array([8, 9, 10], dtype=np.int32),
        "rating": np.array([5, 5, 4], dtype=np.float32),
        "timestamp": np.arange(15, 18, dtype=np.int64),
    }
    test = {
        "user": np.array([0, 1, 2], dtype=np.int32),
        "item": np.array([11, 12, 13], dtype=np.int32),
        "rating": np.array([3, 5, 4], dtype=np.float32),
        "timestamp": np.arange(18, 21, dtype=np.int64),
    }
    return {"train": train, "valid": valid, "test": test}


class _Oracle:
    """只给该用户自己的测试项高分的假模型，用来验证评估流程本身。"""

    def __init__(self, evalset):
        self.by_user = {
            int(u): int(t) for u, t in zip(evalset["users"], evalset["test_items"])
        }

    def score(self, user, candidates):
        target = self.by_user[user]
        return np.array([1.0 if int(c) == target else 0.0 for c in candidates])


def test_candidates_layout_and_negatives():
    ev = build_eval_set(_data(), n_neg=5, seed=0, min_item_count=1)
    seen = {0: {0, 1, 2, 8}, 1: {0, 3, 4, 9}, 2: {5, 6, 7, 10}}
    assert len(ev["users"]) == 3
    for pos, user in enumerate(ev["users"]):
        cand = ev["items"][ev["indptr"][pos] : ev["indptr"][pos + 1]]
        neg_len = int(ev["neg_len"][pos])
        assert cand[-1] == ev["test_items"][pos]
        assert neg_len == 1
        assert neg_len + 5 + 1 == len(cand)
        sampled = set(cand[:5].tolist())
        assert sampled.isdisjoint(seen[int(user)])
        assert ev["test_items"][pos] not in sampled


def test_users_whose_test_item_is_outside_pool_are_dropped():
    data = _data()
    ev = build_eval_set(data, n_neg=3, min_item_count=2)
    # 13 在训练集只出现 1 次，达不到 2，对应用户（2）应被剔除
    assert len(ev["users"]) == 2
    assert 2 not in set(int(u) for u in ev["users"])


def test_empty_evalset_is_handled():
    data = _data()
    ev = build_eval_set(data, n_neg=3, min_item_count=100)
    assert len(ev["users"]) == 0
    assert evaluate(_Oracle(ev), ev, k=10)["ndcg@10"] == 0.0


def test_perfect_model_gets_perfect_scores():
    ev = build_eval_set(_data(), n_neg=20, seed=1, min_item_count=1)
    metrics = evaluate(_Oracle(ev), ev, k=10)
    assert abs(metrics["ndcg@10"] - 1.0) < 1e-9
    assert abs(metrics["recall@10"] - 1.0) < 1e-9
    assert metrics["neg-rate@10"] == 0.0
