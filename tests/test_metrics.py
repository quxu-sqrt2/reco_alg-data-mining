from recommender.metrics import (
    catalog_coverage,
    ndcg_at_k,
    negative_hit_rate_at_k,
    recall_at_k,
)


def test_ndcg_known_value():
    # 第 2 位命中，IDCG 由前 2 个位置构成
    score = ndcg_at_k([1, 2, 3], {2, 4}, k=3)
    assert abs(score - 0.3868528072) < 1e-6


def test_ndcg_no_hit_in_top_k():
    assert ndcg_at_k([1, 2, 3], {2}, k=1) == 0.0


def test_recall_at_k():
    assert recall_at_k([1, 2, 3], {2, 4}, k=3) == 0.5


def test_negative_hit_rate_uses_prefix_only():
    assert negative_hit_rate_at_k([1, 2, 3], {1, 3}, k=2) == 0.5


def test_negative_hit_rate_short_list():
    # 列表不足 k 时按实际长度作分母
    assert abs(negative_hit_rate_at_k([1, 2, 3], {1, 3}, k=5) - 2 / 3) < 1e-9


def test_catalog_coverage():
    assert catalog_coverage([[1, 2], [2, 3]], n_items=5) == 0.6


def test_catalog_coverage_guards_zero_items():
    assert catalog_coverage([[1]], n_items=0) == 0.0
