"""全量排序协议：每个测试项与候选池内全部商品比较，不做负采样。

文献（SASRec / BERT4Rec / TIGER 一类）在 Amazon 5-core 上报的 NDCG@10、
HR@10 基本都是这个口径。我们在 99 负例 + 负反馈的协议下报 0.37 量级，
换成全量排序会掉到 0.0x，两者不可直接比较。这个脚本给出可对齐的数字。

用法：
    python scripts/run_full_ranking.py --users 2000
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
from recommender.models import build_signals


def column_normalized(matrix: csr_matrix) -> csr_matrix:
    norms = np.sqrt(np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64))
    norms[norms == 0] = 1.0
    return (matrix @ diags(1.0 / norms)).T.tocsr()


def sum_rows(matrix: csr_matrix, indices: np.ndarray) -> csr_matrix:
    if len(indices) == 0:
        return csr_matrix((1, matrix.shape[1]), dtype=matrix.dtype)
    block = matrix[indices]
    total = block[0]
    for row in range(1, block.shape[0]):
        total = total + block[row]
    return total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--users", type=int, default=2000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default="outputs/full_ranking.md")
    args = parser.parse_args()

    t0 = time.time()
    data = load_dataset(args.processed)
    ev = build_eval_set(data, n_users=args.users, seed=0, min_item_count=20)
    pool = ev["pool"]
    pool_mask = np.zeros(n_items(data), dtype=bool)
    pool_mask[pool] = True
    print(f"[{time.time()-t0:.0f}s] 用户 {len(ev['users'])}，候选池 {len(pool)}", flush=True)

    counts = np.bincount(data["train"]["item"], minlength=n_items(data)).astype(np.float64)
    liked, disliked = build_signals(data)
    by_liked = column_normalized(liked)
    by_disliked = column_normalized(disliked)

    # 全量排序必须排除训练/验证集已交互商品，否则用户看过的热门片会占满 top-k，
    # 与 SASRec / BERT4Rec 一类论文的口径不一致。
    tr, va = data["train"], data["valid"]
    seen = csr_matrix(
        (
            np.ones(len(tr["user"]) + len(va["user"]), dtype=np.int8),
            (
                np.concatenate([tr["user"], va["user"]]),
                np.concatenate([tr["item"], va["item"]]),
            ),
        ),
        shape=(n_users(data), n_items(data)),
    ).tocsr()

    def mask_seen(score: np.ndarray, user: int) -> np.ndarray:
        score[seen.indices[seen.indptr[user] : seen.indptr[user + 1]]] = -np.inf
        return score

    def top_k_popularity(user):
        score = mask_seen(np.where(pool_mask, counts, -np.inf).astype(np.float64), user)
        return np.argsort(-score, kind="stable")[: args.k]

    def top_k_similarity(user, alpha: float):
        pos = sum_rows(by_liked, liked.indices[liked.indptr[user] : liked.indptr[user + 1]])
        score = np.asarray((by_liked @ pos.T).todense()).ravel()
        if alpha:
            neg = sum_rows(by_disliked, disliked.indices[disliked.indptr[user] : disliked.indptr[user + 1]])
            score = score - alpha * np.asarray((by_disliked @ neg.T).todense()).ravel()
        score = mask_seen(np.where(pool_mask, score, -np.inf), user)
        return np.argsort(-score, kind="stable")[: args.k]

    methods = {
        "popularity": top_k_popularity,
        "itemcf（仅正反馈，α=0）": lambda u: top_k_similarity(u, 0.0),
        "pn-profile（α=0.5）": lambda u: top_k_similarity(u, 0.5),
    }

    results = {}
    for name, fn in methods.items():
        ndcg = hr = 0.0
        for pos, user in enumerate(ev["users"]):
            top = fn(int(user))
            target = int(ev["test_items"][pos])
            ndcg += ndcg_at_k(top, {target}, args.k)
            hr += 1.0 if target in top else 0.0
        n = len(ev["users"])
        results[name] = {"users": n, "ndcg@10": ndcg / n, "hr@10": hr / n,
                         "candidates": int(len(pool))}
        print(f"[{time.time()-t0:.0f}s] {name}: NDCG@10={ndcg/n:.4f} HR@10={hr/n:.4f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(f"# 全量排序协议结果\n\n用户 {len(ev['users'])}（seed 0），每个测试项与候选池内全部 "
                 f"{len(pool)} 个商品比较，不做负采样。\n\n")
        fh.write("| 方法 | NDCG@10 | HR@10 |\n| --- | --- | --- |\n")
        for name, m in results.items():
            fh.write(f"| {name} | {m['ndcg@10']:.4f} | {m['hr@10']:.4f} |\n")
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"written: {out}（{time.time()-t0:.0f}s）")


if __name__ == "__main__":
    main()
