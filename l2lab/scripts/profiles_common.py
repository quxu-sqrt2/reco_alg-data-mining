"""Goodreads 版评测/画像口径定义（嵌套抽样 + LOO + 泄漏排除对）。

与 Amazon 版 profiles_common 同构，适配 goodreads.npz（全局时间切分）：
- pool = train 评分≥20 的书（与上游 run_goodreads_* 口径一致）；
- train_loo: target = 最后一条 train 交互（按 timestamp 排序）；
- val/test 评测用户：固定样本前缀嵌套，画像一次生成全复用；
- 泄漏排除：train-LOO 用户对自己 target 书的评论不进商品画像。
"""
from __future__ import annotations

import numpy as np

from recommender.goodreads import n_items, n_users  # noqa: E402

TRAIN_USERS = 30000  # 上限，实际取全部满足条件者（约 1.3-1.6 万）
VAL_USERS = 2000
TEST_USERS = 2000
SEED = 7


def _order_by_time(data):
    """user × (item, rating) 按 timestamp 升序（全局时间切分数据已是时间序，稳妥再排一次）。"""
    tr = data["train"]
    order = np.lexsort((tr["timestamp"], tr["user"]))
    return tr["user"][order], tr["item"][order], tr["rating"][order], tr["timestamp"][order]


def user_hist(data):
    """按用户分组的时间序 CSR：返回 ptr, items, ratings（train split）。"""
    from recommender.goodreads import n_users

    u, i, r, _ts = _order_by_time(data)
    n = n_users(data)
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(u, minlength=n), out=ptr[1:])
    return ptr, i.astype(np.int64), r.astype(np.float32)


def pool_ids(data, min_count: int = 20) -> np.ndarray:
    from recommender.goodreads import n_items

    counts = np.bincount(data["train"]["item"], minlength=n_items(data))
    return np.flatnonzero(counts >= min_count).astype(np.int64)


def train_loo(data, n_users_cap: int = TRAIN_USERS, seed: int = SEED, min_count: int = 20):
    """train-split LOO：target=最后一条 train 交互且 ∈pool，历史≥2 条。确定性抽样。"""
    pool = pool_ids(data, min_count)
    in_pool = np.zeros(n_items(data), dtype=bool)
    in_pool[pool] = True
    ptr, items, _r = user_hist(data)
    lens = np.diff(ptr)
    last = np.maximum(ptr[1:] - 1, 0)
    last_item = np.where(lens > 0, items[last], -1)
    ok = (lens >= 2) & (last_item >= 0) & in_pool[np.maximum(last_item, 0)]
    cand = np.flatnonzero(ok)
    if len(cand) > n_users_cap:
        rng = np.random.default_rng(seed)
        cand = cand[np.sort(rng.choice(len(cand), size=n_users_cap, replace=False))]
    return cand.astype(np.int64), last_item[cand].astype(np.int64)


def val_eval(data, n_users: int = VAL_USERS, seed: int = SEED):
    """val 目标用户：valid 期 4-5★ 且书 ∈pool，固定样本前缀嵌套。"""
    full = _future_eval(data, split=1, n_users=VAL_USERS, seed=seed)
    n = min(n_users, len(full["users"]))
    return {"users": full["users"][:n], "targets": full["targets"][:n]}


def test_eval(data, n_users: int = TEST_USERS, seed: int = 0):
    """test 目标用户：test 期 4-5★ 且书 ∈pool，固定样本前缀嵌套。"""
    full = _future_eval(data, split=2, n_users=TEST_USERS, seed=seed)
    n = min(n_users, len(full["users"]))
    return {"users": full["users"][:n], "targets": full["targets"][:n]}


def _future_eval(data, split: int, n_users: int, seed: int):
    in_pool = np.zeros(n_items(data), dtype=bool)
    in_pool[pool_ids(data)] = True
    part = data[["valid", "test"][split - 1]]
    mask = (part["rating"] >= 4) & in_pool[part["item"]]
    users, targets = part["user"][mask].astype(np.int64), part["item"][mask].astype(np.int64)
    order = np.lexsort((targets, users))
    users, targets = users[order], targets[order]
    # 每用户取一条（第一条 4-5★ 目标）
    first = np.ones(len(users), dtype=bool)
    first[1:] = users[1:] != users[:-1]
    users, targets = users[first], targets[first]
    rng = np.random.default_rng(seed)
    if len(users) > n_users:
        keep = np.sort(rng.choice(len(users), size=n_users, replace=False))
        users, targets = users[keep], targets[keep]
    return {"users": users, "targets": targets}


def loo_exclude_pairs(data) -> set[tuple[int, int]]:
    """train-LOO 用户的 (user, target) 对：这些用户评自己 target 的评论不进商品画像。"""
    users, targets = train_loo(data)
    return set(zip(users.tolist(), targets.tolist()))


if __name__ == "__main__":
    import time
    from recommender.goodreads import load_goodreads, n_items

    t0 = time.perf_counter()
    data = load_goodreads("data/processed_goodreads/goodreads.npz")
    tru, tgt = train_loo(data)
    va = val_eval(data)
    te = test_eval(data, 200)
    print(f"n_items={n_items(data)} pool={len(pool_ids(data))} train_loo={len(tru)} "
          f"val={len(va['users'])} test200={len(te['users'])} {time.perf_counter()-t0:.0f}s")
