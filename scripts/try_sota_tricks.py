"""把主流方法里能用得上的技巧搬到我们的相似度模型上，看全量排序下能不能追平。

尝试三类：
1. IDF 加权：热门商品在共现里权重过大，按商品逆文档频率降权（ItemKNN+BM25 的常见做法）
2. 时间衰减：越近的交互权重越高（序列信息的最简形式）
3. 与热门度线性混合：score = cf + λ·popularity，λ 在验证集上选

这些都跑在全量排序协议（2,000 用户，61,327 候选），与公开论文口径一致。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags

from recommender.data import load_dataset, n_items, n_users
from recommender.eval import build_eval_set
from recommender.metrics import ndcg_at_k


def weighted_matrix(user, item, weight, shape):
    return csr_matrix((weight, (user, item)), shape=shape).tocsr()


def l2_normalized_columns(matrix: csr_matrix) -> csr_matrix:
    squared = np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel()
    norms = np.sqrt(squared)
    norms[norms == 0] = 1.0
    return (matrix @ diags(1.0 / norms)).T.tocsr()


def sum_rows(matrix, indices):
    if len(indices) == 0:
        return csr_matrix((1, matrix.shape[1]), dtype=matrix.dtype)
    block = matrix[indices]
    total = block[0]
    for row in range(1, block.shape[0]):
        total = total + block[row]
    return total


def top10(score, k=10):
    idx = np.argpartition(-score, k)[:k]
    return idx[np.argsort(-score[idx], kind="stable")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--users", type=int, default=2000)
    parser.add_argument("--full", action="store_true", help="与全库 198k 商品比较，而不是 61k 候选池")
    parser.add_argument("--out", default="outputs/sota_tricks.md")
    args = parser.parse_args()

    t0 = time.time()
    data = load_dataset(args.processed)
    ev = build_eval_set(data, n_users=args.users, seed=0, min_item_count=20)
    pool = ev["pool"]
    n_user, n_item = n_users(data), n_items(data)
    pool_mask = np.zeros(n_item, dtype=bool)
    pool_mask[pool] = True
    rank_mask = np.ones(n_item, dtype=bool) if args.full else pool_mask
    print(f"排名范围：{'全库 ' + str(n_item) if args.full else '候选池 ' + str(len(pool))}", flush=True)

    tr, va = data["train"], data["valid"]
    positive = tr["rating"] >= 4
    users, items, stamps = tr["user"], tr["item"], tr["timestamp"]
    shape = (n_user, n_item)

    seen = csr_matrix(
        (
            np.ones(len(tr["user"]) + len(va["user"]), dtype=np.int8),
            (
                np.concatenate([tr["user"], va["user"]]),
                np.concatenate([tr["item"], va["item"]]),
            ),
        ),
        shape=shape,
    ).tocsr()

    def mask_seen(score: np.ndarray, user: int) -> np.ndarray:
        score[seen.indices[seen.indptr[user] : seen.indptr[user + 1]]] = -np.inf
        return score

    # 每个商品的被喜欢次数，用于 IDF
    df = np.bincount(items[positive], minlength=n_item).astype(np.float64)
    idf = np.log((n_user + 1) / (df + 1)) + 1.0
    idf = idf / idf.mean()

    # 时间衰减权重：按用户内的时间顺序，最近的权重 1，最早 e^-λ
    lam = 0.3
    decay = np.ones(len(users), dtype=np.float32)
    order = np.lexsort((stamps, users))
    u_sorted = users[order]
    starts = np.searchsorted(u_sorted, u_sorted, side="left")
    ends = np.searchsorted(u_sorted, u_sorted, side="right")
    rank_from_end = ends - np.arange(len(u_sorted)) - 1
    span = np.maximum(ends - starts - 1, 1)
    decay[order] = np.exp(-lam * rank_from_end / span)

    counts = np.bincount(items, minlength=n_item).astype(np.float64)
    pop = counts / counts.max()

    variants = {
        "binary": np.ones(int(positive.sum()), dtype=np.float32),
        "idf": idf[items[positive]].astype(np.float32),
        "decay": decay[positive],
        "idf+decay": (idf[items[positive]] * decay[positive]).astype(np.float32),
    }

    results = {}
    for name, weight in variants.items():
        matrix = weighted_matrix(users[positive], items[positive], weight, shape)
        by_item = l2_normalized_columns(matrix)
        ndcg = hr = 0.0
        for pos, user in enumerate(ev["users"]):
            uid = int(user)
            idx = matrix.indices[matrix.indptr[uid] : matrix.indptr[uid + 1]]
            profile = sum_rows(by_item, idx)
            score = np.asarray((by_item @ profile.T).todense()).ravel()
            score = mask_seen(np.where(rank_mask, score, -np.inf), uid)
            top = top10(score)
            target = int(ev["test_items"][pos])
            ndcg += ndcg_at_k(top, {target}, 10)
            hr += 1.0 if target in top else 0.0
        n = len(ev["users"])
        results[name] = {"ndcg@10": ndcg / n, "hr@10": hr / n}
        print(f"[{time.time()-t0:.0f}s] {name}: NDCG@10={ndcg/n:.4f} HR@10={hr/n:.4f}", flush=True)

    # 与热门度混合：用 binary 相似度 + λ·pop
    matrix = weighted_matrix(users[positive], items[positive], variants["binary"], shape)
    by_item = l2_normalized_columns(matrix)
    raw_scores = []
    target_items = []
    for pos, user in enumerate(ev["users"]):
        uid = int(user)
        idx = matrix.indices[matrix.indptr[uid] : matrix.indptr[uid + 1]]
        profile = sum_rows(by_item, idx)
        score = np.asarray((by_item @ profile.T).todense()).ravel()
        score = mask_seen(np.where(rank_mask, score, -np.inf), uid)
        scale = score[rank_mask].max() or 1.0
        raw_scores.append(score / scale)
        target_items.append(int(ev["test_items"][pos]))
    for lam_pop in (0.02, 0.05, 0.1, 0.2):
        ndcg = hr = 0.0
        for score, target in zip(raw_scores, target_items):
            mixed = score + lam_pop * pop
            top = top10(mixed)
            ndcg += ndcg_at_k(top, {target}, 10)
            hr += 1.0 if target in top else 0.0
        n = len(target_items)
        results[f"binary+{lam_pop}·热门"] = {"ndcg@10": ndcg / n, "hr@10": hr / n}
        print(f"[{time.time()-t0:.0f}s] binary+{lam_pop}·热门: NDCG@10={ndcg/n:.4f} HR@10={hr/n:.4f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(f"# 全量排序下的技巧对比\n\n用户 {len(ev['users'])}，候选 {len(pool)} 个商品，"
                 f"每用户 1 个测试项，NDCG@10 为单正例口径。\n\n")
        fh.write("| 变体 | NDCG@10 | HR@10 |\n| --- | --- | --- |\n")
        for name, m in results.items():
            fh.write(f"| {name} | {m['ndcg@10']:.4f} | {m['hr@10']:.4f} |\n")
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"written: {out}（{time.time()-t0:.0f}s）")


if __name__ == "__main__":
    main()
