"""留一法切分与负采样。

输入约定：``interactions[user] = [(item, rating, timestamp), ...]``，字段顺序固定。
"""

from __future__ import annotations

import random
from typing import Dict, List, Sequence

Record = tuple  # (item, rating, timestamp)


def positive_items(records: Sequence[Record], min_rating: float = 4.0) -> List[int]:
    return [item for item, rating, _ in records if rating >= min_rating]


def negative_items(records: Sequence[Record], max_rating: float = 2.0) -> List[int]:
    return [item for item, rating, _ in records if rating <= max_rating]


def build_split(
    interactions: Dict[int, List[Record]],
    pool: Sequence[int],
    n_neg: int = 99,
    seed: int = 0,
    min_history: int = 3,
) -> Dict[int, dict]:
    """每个用户留时间上最后一条交互作测试，从 pool 里采 n_neg 个未见过的商品作候选。

    返回 ``{user: {train, test_item, test_rating, candidates}}``，candidates 已含测试项。
    """
    rng = random.Random(seed)
    pool_set = set(pool)
    splits: Dict[int, dict] = {}
    for user, records in interactions.items():
        if len(records) < min_history:
            continue
        ordered = sorted(records, key=lambda r: r[2])
        test_item, test_rating, _ = ordered[-1]
        seen = {item for item, _, _ in ordered}
        candidates = [item for item in pool_set if item not in seen]
        negatives = rng.sample(candidates, min(n_neg, len(candidates)))
        splits[user] = {
            "train": ordered[:-1],
            "test_item": test_item,
            "test_rating": test_rating,
            "candidates": negatives + [test_item],
        }
    return splits
