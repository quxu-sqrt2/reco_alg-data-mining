import numpy as np

from recommender.models import PNProfile, WithTieBreak


def _data():
    train = {
        "user": np.array([0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int32),
        "item": np.array([0, 1, 2, 0, 3, 2, 1, 4], dtype=np.int32),
        "rating": np.array([5, 5, 1, 5, 5, 5, 5, 5], dtype=np.float32),
        "timestamp": np.arange(8, dtype=np.int64),
    }
    empty = {k: np.array([], dtype=train[k].dtype) for k in train}
    valid = {
        "user": np.array([0, 1, 2], dtype=np.int32),
        "item": np.array([5, 5, 5], dtype=np.int32),
        "rating": np.array([5, 5, 5], dtype=np.float32),
        "timestamp": np.arange(7, 10, dtype=np.int64),
    }
    return {"train": train, "valid": valid, "test": empty}


def test_disliked_item_scores_lower_with_larger_alpha():
    data = _data()
    candidates = np.array([2, 3, 4], dtype=np.int32)
    flat = PNProfile(data, alpha=0.0).score(0, candidates)
    penalised = PNProfile(data, alpha=2.0).score(0, candidates)
    assert flat[0] > 0  # 商品 2 与用户喜欢过的商品 0、1 有共同用户
    assert penalised[0] < flat[0]


def test_alpha_zero_matches_positive_only_similarity():
    data = _data()
    candidates = np.array([3, 4], dtype=np.int32)
    model = PNProfile(data, alpha=0.0)
    scores = model.score(0, candidates)
    assert (scores >= 0).all()


class _Constant:
    name = "const"

    def score(self, user, candidates):
        return np.zeros(len(candidates))


def test_tie_break_prefers_popular_items():
    counts = np.array([0.0, 5.0, 10.0, 1.0])
    model = WithTieBreak(_Constant(), counts, eps=1e-3)
    candidates = np.array([0, 1, 2], dtype=np.int32)
    scores = model.score(0, candidates)
    order = candidates[np.argsort(-scores, kind="stable")]
    assert list(order) == [2, 1, 0]


def test_tie_break_does_not_override_real_signal():
    class _Signal:
        name = "sig"

        def score(self, user, candidates):
            return np.array([0.9, 0.1, 0.2])

    counts = np.array([0.0, 1.0, 100.0])
    model = WithTieBreak(_Signal(), counts, eps=1e-3)
    candidates = np.array([0, 1, 2], dtype=np.int32)
    scores = model.score(0, candidates)
    assert np.argmax(scores) == 0  # 热门度只该打破并列，不能盖过真实信号
