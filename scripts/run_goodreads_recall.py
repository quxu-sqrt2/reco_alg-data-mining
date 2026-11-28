"""加一路文本召回，看能否抬高 Recall@200，再在真实候选集上重排。

候选 = 协同 top-200 ∪ 文本 top-200（去重），再按 S = norm(B) − α·norm(D) + β·A 重排。
未召回的测试正例按 0 分计入整体 NDCG，不只统计召回到的子集。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recommender.aspects import tally  # noqa: E402
from recommender.goodreads import build_eval, load_goodreads, n_items, n_users  # noqa: E402
from recommender.metrics import ndcg_at_k  # noqa: E402
from recommender.models import _minmax  # noqa: E402

from run_goodreads_fusion import load_reviews  # noqa: E402
from run_goodreads_main import SharedPenalty, sum_rows  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed_goodreads/goodreads.npz")
    ap.add_argument("--text", default="data/processed_goodreads/book_text.tsv")
    ap.add_argument("--reviews", default="data/processed_goodreads/reviews_train.jsonl")
    ap.add_argument("--users", type=int, default=1500)
    ap.add_argument("--recall-k", type=int, default=200)
    ap.add_argument("--tau", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=0.4)
    ap.add_argument("--out", default="outputs/goodreads_recall.md")
    ap.add_argument("--random-control", action="store_true", help="把 D 和 A 打乱，检验并列假象")
    args = ap.parse_args()

    t0 = time.time()
    data = load_goodreads(args.data)
    ev = build_eval(data, n_users_cap=args.users, seed=0, min_item_count=20)
    pool = ev["pool"]
    ni = n_items(data)
    in_pool = np.zeros(ni, dtype=bool)
    in_pool[pool] = True

    books = Path("data/processed_goodreads/books.txt").read_text(encoding="utf-8").split()
    b2i = {b: i for i, b in enumerate(books)}
    corpus = [""] * ni
    with open(args.text, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            idx = b2i.get(parts[0])
            if idx is not None:
                corpus[idx] = " ".join([parts[1], parts[2], parts[3]])
    vec = TfidfVectorizer(stop_words="english", min_df=2, max_features=300_000, sublinear_tf=True)
    text_matrix = vec.fit_transform(corpus).tocsr()
    print(f"[{time.time()-t0:.0f}s] 文本矩阵 {text_matrix.shape}，非空 {sum(1 for c in corpus if c)}", flush=True)

    shared = SharedPenalty(data)
    user_mentions, book_pos, book_neg, user_item_counts, _ = tally(load_reviews(args.reviews))

    tr = data["train"]
    liked = defaultdict(list)
    for u, b, r in zip(tr["user"], tr["item"], tr["rating"]):
        if r >= 4:
            liked[int(u)].append(int(b))
    user_item_text = defaultdict(list)
    for u, b in zip(tr["user"], tr["item"]):
        user_item_text[int(u)].append(int(b))
    for u, b in zip(data["valid"]["user"], data["valid"]["item"]):
        user_item_text[int(u)].append(int(b))

    def text_profile(u):
        items = liked.get(u) or []
        if not items:
            return None
        block = text_matrix[items]
        prof = csr_matrix(block.sum(axis=0))
        norm = np.sqrt(prof.multiply(prof).sum())
        return prof / norm if norm > 0 else None

    def aspect_vec(u, cand, test_item):
        own = user_item_counts.get((u, test_item)) or {}
        w = {}
        for a, c in (user_mentions.get(u) or {}).items():
            eff = c - own.get(a, 0)
            if eff > 0:
                w[a] = float(np.log1p(eff))
        total = sum(w.values())
        if not total:
            return np.zeros(len(cand))
        w = {a: v / total for a, v in w.items()}
        out = np.zeros(len(cand))
        for k, x in enumerate(cand.tolist()):
            acc = 0.0
            for a, wa in w.items():
                p, n = book_pos.get(x, {}).get(a, 0), book_neg.get(x, {}).get(a, 0)
                if p + n:
                    acc += wa * (p - n) / (p + n + args.tau)
            out[k] = acc
        return out

    R = shared.by_item[pool]
    pool_text = text_matrix[pool]
    recall_b = recall_t = recall_u = 0
    ndcg_b, ndcg_d, ndcg_a, ndcg_full = [], [], [], []
    cand_sizes = []

    for pos, u in enumerate(ev["users"]):
        u = int(u)
        test_item = int(ev["test_items"][pos])
        seen = set(user_item_text.get(u, []))

        # 协同 top-K
        pos_items = shared.pos_items.get(u, [])
        if pos_items:
            w = sum_rows(shared.by_item, np.asarray(pos_items))
            scores_b = (R @ w.T).toarray().ravel()
        else:
            scores_b = np.zeros(len(pool))
        blocked = np.isin(pool, list(seen))
        scores_b[blocked] = -np.inf
        k = min(args.recall_k, int((~blocked).sum()))
        order_b = np.argsort(-scores_b, kind="stable")[:k]
        cand_b = pool[order_b]

        # 文本 top-K
        prof = text_profile(u)
        if prof is None:
            cand_t = np.empty(0, dtype=np.int32)
        else:
            scores_t = (pool_text @ prof.T).toarray().ravel()
            scores_t[blocked] = -np.inf
            order_t = np.argsort(-scores_t, kind="stable")[:k]
            cand_t = pool[order_t]

        union = np.unique(np.concatenate([cand_b, cand_t]))
        union = np.array([x for x in union if x not in seen], dtype=np.int32)
        cand_sizes.append(len(union))
        cand_b_f = np.array([x for x in cand_b if x not in seen], dtype=np.int32)

        recall_b += int(test_item in set(cand_b_f.tolist()))
        recall_t += int(test_item in set(cand_t.tolist()))
        recall_u += int(test_item in set(union.tolist()))

        b = _minmax(shared.base(u, union))
        d = _minmax(shared.penalty(u, union))
        a = aspect_vec(u, union, test_item)
        full = b - args.alpha * d + args.beta * a

        if args.random_control:
            rng = np.random.default_rng(pos)
            d = rng.permutation(d)
            a = rng.permutation(a)
            full = b - args.alpha * d + args.beta * a
        bd = b - args.alpha * d
        ba = b + args.beta * a
        for arr, sc in ((ndcg_b, b), (ndcg_d, bd), (ndcg_a, ba), (ndcg_full, full)):
            top = union[np.argsort(-sc, kind="stable")[:10]]
            arr.append(ndcg_at_k(top, {test_item}, 10))

    n = len(ev["users"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "users": n,
        "recall200_collab": recall_b / n,
        "recall200_text": recall_t / n,
        "recall200_union": recall_u / n,
        "ndcg10_union_b": float(np.mean(ndcg_b)),
        "ndcg10_union_bd": float(np.mean(ndcg_d)),
        "ndcg10_union_ba": float(np.mean(ndcg_a)),
        "ndcg10_union_full": float(np.mean(ndcg_full)),
        "avg_candidates": float(np.mean(cand_sizes)),
        "delta_full_vs_b": float(np.mean(np.array(ndcg_full) - np.array(ndcg_b))),
        "t_full_vs_b": float((np.mean(np.array(ndcg_full) - np.array(ndcg_b))) /
                              (np.std(np.array(ndcg_full) - np.array(ndcg_b), ddof=1) /
                               np.sqrt(len(ndcg_full)))),
    }
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(f"# 文本召回通道\n\n用户 {n}，池 {len(pool)}，top-{args.recall_k} 召回，"
                 f"候选 = 协同 ∪ 文本（去重、剔除已读）。\n\n")
        fh.write(f"- Recall@{args.recall_k}（协同）：{summary['recall200_collab']:.1%}\n")
        fh.write(f"- Recall@{args.recall_k}（文本）：{summary['recall200_text']:.1%}\n")
        fh.write(f"- Recall@{args.recall_k}（并集）：{summary['recall200_union']:.1%}\n")
        fh.write(f"- 平均候选数：{summary['avg_candidates']:.0f}\n\n")
        fh.write("| 重排方式 | NDCG@10（未召回按 0 计） |\n| --- | --- |\n")
        fh.write(f"| 协同 B | {summary['ndcg10_union_b']:.4f} |\n")
        fh.write(f"| B − αD | {summary['ndcg10_union_bd']:.4f} |\n")
        fh.write(f"| B + βA | {summary['ndcg10_union_ba']:.4f} |\n")
        fh.write(f"| B − αD + βA | {summary['ndcg10_union_full']:.4f} |\n")
        fh.write(f"\n完整方法相对 B：ΔNDCG {summary['delta_full_vs_b']:+.4f}，配对 t={summary['t_full_vs_b']:+.2f}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"written: {out}（{time.time()-t0:.0f}s）")


if __name__ == "__main__":
    main()
