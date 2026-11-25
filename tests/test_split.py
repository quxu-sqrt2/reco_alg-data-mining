from recommender.split import build_split, negative_items, positive_items


def test_test_item_is_latest_by_timestamp():
    records = [(10, 5.0, 100), (20, 1.0, 300), (30, 4.0, 200)]
    splits = build_split({1: records}, pool=range(1, 51))
    assert splits[1]["test_item"] == 20
    assert splits[1]["test_rating"] == 1.0
    assert {item for item, _, _ in splits[1]["train"]} == {10, 30}


def test_candidates_exclude_seen_and_include_test_item():
    records = [(10, 5.0, 1), (20, 3.0, 2), (30, 4.0, 3)]
    splits = build_split({1: records}, pool=range(1, 51), n_neg=10, seed=7)
    candidates = splits[1]["candidates"]
    assert candidates[-1] == 30
    assert len(candidates) == 11
    assert set(candidates[:10]).isdisjoint({10, 20, 30})


def test_same_seed_is_deterministic():
    records = [(i, 3.0, i) for i in range(5)]
    a = build_split({1: records}, pool=range(100), seed=42)
    b = build_split({1: records}, pool=range(100), seed=42)
    assert a[1]["candidates"] == b[1]["candidates"]


def test_short_history_is_skipped():
    splits = build_split({1: [(1, 5.0, 1), (2, 4.0, 2)]}, pool=range(10), min_history=3)
    assert splits == {}


def test_positive_and_negative_items():
    records = [(1, 5.0, 1), (2, 4.0, 2), (3, 3.0, 3), (4, 2.0, 4), (5, 1.0, 5)]
    assert positive_items(records) == [1, 2]
    assert negative_items(records) == [4, 5]
