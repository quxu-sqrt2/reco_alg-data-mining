"""Goodreads 数据集读取与评估集构造。

与 Amazon 版的分工一致，但时间切分是全局的（1127.md 第七节）：
train 取最早 80%，valid 接下来 10%，test 最后 10%。
"""

from __future__ import annotations

import numpy as np

SPLITS = ("train", "valid", "test")


def load_goodreads(path: str) -> dict[str, dict[str, np.ndarray]]:
    with np.load(path) as z:
        split, user, item = z["split"], z["user"], z["book"]
        rating, stamp = z["rating"], z["timestamp"]
    out = {}
    for name, code in zip(SPLITS, (0, 1, 2)):
        m = split == code
        out[name] = {
            "user": user[m].astype(np.int32),
            "item": item[m].astype(np.int32),
            "rating": rating[m].astype(np.float32),
            "timestamp": stamp[m].astype(np.int64),
        }
    return out


def n_items(data) -> int:
    return int(max(data[s]["item"].max() for s in SPLITS if len(data[s]["item"]))) + 1


def n_users(data) -> int:
    return int(max(data[s]["user"].max() for s in SPLITS if len(data[s]["user"]))) + 1


def build_eval(data, n_neg: int = 99, seed: int = 0, n_users_cap: int | None = None,
               min_item_count: int = 20, max_low_per_user: int = 3):
    """候选 = 99 个随机未读书 + 测试期正例 + 至多 max_low_per_user 个测试期负例。

    测试期负例从未进入训练，因此既不是"照着答案改卷"，也能量化踩雷。
    """
    tr, va, te = data["train"], data["valid"], data["test"]
    nu, ni = n_users(data), n_items(data)
    counts = np.bincount(tr["item"], minlength=ni)
    pool = np.flatnonzero(counts >= min_item_count).astype(np.int32)
    in_pool = np.zeros(ni, dtype=bool)
    in_pool[pool] = True

    # 每用户：训练+验证见过的书（用于排除）
    seen = {}
    for split in (tr, va):
        for u, i in zip(split["user"], split["item"]):
            seen.setdefault(int(u), set()).add(int(i))

    # 测试期：正例（4–5 星）与负例（1–2 星）
    pos, neg = {}, {}
    for u, i, r in zip(te["user"], te["item"], te["rating"]):
        u, i, r = int(u), int(i), float(r)
        if r >= 4:
            pos.setdefault(u, []).append(i)
        elif r <= 2:
            neg.setdefault(u, []).append(i)

    users = sorted(pos)
    if n_users_cap and n_users_cap < len(users):
        picked = np.random.default_rng(seed + 1).choice(len(users), n_users_cap, replace=False)
        users = [users[k] for k in sorted(picked)]

    rng = np.random.default_rng(seed)
    indptr = [0]
    items_out, neg_len, pos_count = [], [], []
    kept_users = []
    for u in users:
        seen_u = seen.get(u, set())
        test_item = pos[u][rng.integers(0, len(pos[u]))]
        draw = pool[rng.integers(0, len(pool), size=n_neg + 8)]
        bad = np.isin(draw, list(seen_u)) | (draw == test_item)
        while bad.any():
            draw[bad] = pool[rng.integers(0, len(pool), size=int(bad.sum()))]
            bad = np.isin(draw, list(seen_u)) | (draw == test_item)
        lows = [x for x in neg.get(u, []) if x not in seen_u][:max_low_per_user]
        arr = np.concatenate([draw[:n_neg], lows, [test_item]]).astype(np.int32)
        items_out.append(arr)
        neg_len.append(len(lows))
        pos_count.append(len(pos[u]))
        kept_users.append(u)
        indptr.append(indptr[-1] + len(arr))

    return {
        "users": np.asarray(kept_users, dtype=np.int32),
        "indptr": np.asarray(indptr, dtype=np.int64),
        "items": np.concatenate(items_out).astype(np.int32),
        "test_items": np.asarray([a[-1] for a in items_out], dtype=np.int32),
        "neg_len": np.asarray(neg_len, dtype=np.int32),
        "pool": pool,
        "n_items": len(pool),
        "n_all_items": ni,
    }
