"""Top-N 推荐评估指标。

排序列表按分数从高到低，第一个元素是第 1 位。
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def ndcg_at_k(ranked: Sequence, relevant: Iterable, k: int) -> float:
    """二值相关性的 NDCG@k。"""
    relevant = set(relevant)
    if not relevant or k <= 0:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(ranked[:k], start=1)
        if item in relevant
    )
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked: Sequence, relevant: Iterable, k: int) -> float:
    relevant = set(relevant)
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def negative_hit_rate_at_k(ranked: Sequence, negatives: Iterable, k: int) -> float:
    """前 k 位中属于负反馈集合的比例。"""
    top = list(ranked[:k])
    if not top:
        return 0.0
    negatives = set(negatives)
    return sum(1 for item in top if item in negatives) / len(top)


def catalog_coverage(all_recommendations: Iterable[Sequence], n_items: int) -> float:
    """所有用户推荐列表中出现的不同商品数 / 商品总数。"""
    if n_items <= 0:
        return 0.0
    seen = set()
    for recs in all_recommendations:
        seen.update(recs)
    return len(seen) / n_items
