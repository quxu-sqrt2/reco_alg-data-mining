"""候选集构造与统一评估协议。

候选集 = 该用户 train 里打过 1–2 星的商品 + 99 个随机未交互商品 + 测试项。
把用户明确讨厌的商品放进候选集，neg-rate@10 才有意义；否则标准留一法把
所有已交互商品都排除，避开踩雷这件事根本无从度量。
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .data import n_items as item_count
from .data import n_users as user_count
from .metrics import ndcg_at_k, negative_hit_rate_at_k, recall_at_k


def _counts_to_csr(users, items, shape):
    data = np.ones(len(users), dtype=np.int8)
    return csr_matrix((data, (users, items)), shape=shape).tocsr()


def build_eval_set(
    data,
    n_neg: int = 99,
    seed: int = 0,
    n_users: int | None = None,
    min_item_count: int = 20,
) -> dict:
    """返回评估用的候选集（CSR 形式）与参考集合。

    min_item_count：只保留训练集中至少有这么多条评分的商品作为候选池。
    Amazon 5-core 极度稀疏（商品评分中位数 11），不做这一步 ItemCF 的
    共现几乎全为 0。测试项不在池内的用户会被跳过。
    """
    tr, va, te = data["train"], data["valid"], data["test"]
    n_user = user_count(data)
    n_item = item_count(data)

    counts = np.bincount(tr["item"], minlength=n_item)
    pool = np.flatnonzero(counts >= min_item_count).astype(np.int32)
    in_pool = np.zeros(n_item, dtype=bool)
    in_pool[pool] = True

    seen = _counts_to_csr(
        np.concatenate([tr["user"], va["user"]]),
        np.concatenate([tr["item"], va["item"]]),
        (n_user, n_item),
    )
    disliked = _counts_to_csr(
        tr["user"][tr["rating"] <= 2.0], tr["item"][tr["rating"] <= 2.0], (n_user, n_item)
    )

    keep = in_pool[te["item"]]
    test_users = te["user"].astype(np.int64)[keep]
    test_items = te["item"].astype(np.int64)[keep]
    if n_users is not None and n_users < len(test_users):
        picked = np.random.default_rng(seed + 1).choice(len(test_users), size=n_users, replace=False)
        picked.sort()
        test_users, test_items = test_users[picked], test_items[picked]

    rng = np.random.default_rng(seed)
    indptr = [0]
    items_out: list[np.ndarray] = []
    neg_len: list[int] = []

    for user, test_item in zip(test_users, test_items):
        row = seen.indices[seen.indptr[user] : seen.indptr[user + 1]]
        draw = pool[rng.integers(0, len(pool), size=n_neg + 8)]
        bad = np.isin(draw, row) | (draw == test_item)
        while bad.any():
            draw[bad] = pool[rng.integers(0, len(pool), size=int(bad.sum()))]
            bad = np.isin(draw, row) | (draw == test_item)
        sampled = draw[:n_neg]
        neg = disliked.indices[disliked.indptr[user] : disliked.indptr[user + 1]]
        # 负反馈商品不受候选池限制：用户真实打过低分的商品本来就该能被排进来。
        # 顺序固定为 随机负例 → 负反馈商品 → 测试项。
        items_out.append(np.concatenate([sampled, neg, [test_item]]))
        neg_len.append(len(neg))
        indptr.append(indptr[-1] + n_neg + len(neg) + 1)

    return {
        "users": test_users.astype(np.int32),
        "indptr": np.asarray(indptr, dtype=np.int64),
        "items": np.concatenate(items_out).astype(np.int32) if items_out else np.empty(0, np.int32),
        "test_items": test_items.astype(np.int32),
        "neg_len": np.asarray(neg_len, dtype=np.int32),
        "pool": pool,
        "n_items": len(pool),
        "n_all_items": n_item,
    }


def evaluate_per_user(model, evalset: dict, k: int = 10) -> dict:
    """逐用户计算指标，返回数组，便于按历史长度分桶。"""
    users, indptr, items = evalset["users"], evalset["indptr"], evalset["items"]
    neg_len = evalset["neg_len"]
    recommended = np.zeros(evalset["n_all_items"], dtype=bool)
    ndcg = np.zeros(len(users))
    recall = np.zeros(len(users))
    negrate = np.zeros(len(users))

    for pos, user in enumerate(users):
        cand = items[indptr[pos] : indptr[pos + 1]]
        scores = np.asarray(model.score(int(user), cand), dtype=np.float64)
        top = cand[np.argsort(-scores, kind="stable")[:k]]
        test_item = int(evalset["test_items"][pos])
        end = int(indptr[pos + 1]) - 1
        neg = items[end - int(neg_len[pos]) : end]
        ndcg[pos] = ndcg_at_k(top, {test_item}, k)
        recall[pos] = recall_at_k(top, {test_item}, k)
        negrate[pos] = negative_hit_rate_at_k(top, set(neg.tolist()), k)
        recommended[top] = True

    return {
        "ndcg": ndcg,
        "recall": recall,
        "negrate": negrate,
        "has_neg": neg_len > 0,
        "coverage": (
            float(recommended[evalset["pool"]].sum()) / evalset["n_items"]
            if evalset["n_items"]
            else 0.0
        ),
    }


def summarize(per_user: dict, name: str) -> dict:
    n = len(per_user["ndcg"])
    if n == 0:
        return {"name": name, "users": 0, "ndcg@10": 0.0, "recall@10": 0.0,
                "neg-rate@10": 0.0, "neg-rate@10|有负反馈": 0.0, "users-with-neg": 0,
                "coverage": 0.0}
    has_neg = per_user["has_neg"]
    return {
        "name": name,
        "users": n,
        "ndcg@10": float(per_user["ndcg"].mean()),
        "recall@10": float(per_user["recall"].mean()),
        "neg-rate@10": float(per_user["negrate"].mean()),
        "neg-rate@10|有负反馈": float(per_user["negrate"][has_neg].mean()) if has_neg.any() else 0.0,
        "users-with-neg": int(has_neg.sum()),
        "coverage": per_user["coverage"],
    }


def evaluate(model, evalset: dict, k: int = 10) -> dict:
    return summarize(evaluate_per_user(model, evalset, k), getattr(model, "name", "model"))
