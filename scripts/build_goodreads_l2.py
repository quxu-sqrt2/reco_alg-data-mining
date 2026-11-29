"""协议二真实漏斗上的 L1/L2 重排对比（Goodreads）。

候选 = 协同 top-500 ∪ 文本 top-500（与 run_goodreads_recall 完全同口径，均 830 本，
未召回按 0 计）。L1 = norm(B)（可加 −α·norm(D)+β·A）取 top-K；L2 = 0.8B 两两画像
模型对 top-K 全配对，胜场和重排。对照：L1-only 的 NDCG@10（复现值 0.01298）。

    PYTHONPATH=src:scripts:../reco_alg-data-mining/startlux_service \\
      ../reco_alg-data-mining/startlux_service/.venv/bin/python \\
      scripts/build_goodreads_l2.py --users 1500 --topk 30 --adapter outputs/pairwise_gr/adapter
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

PROC = Path("data/processed_goodreads")
OUTP = Path("outputs/profiles_pool")
T0 = time.perf_counter()
INSTRUCTIONS = ("Based on the reader's taste profile, which of these two books would "
                "the reader enjoy more? Choose the one they'd like better.")
INSTRUCTIONS_RAW = ("Based on the reader's reading history, which of these two books would "
                    "the reader enjoy more? Choose the one they'd like better.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--options-source", choices=["profile", "raw"], default="profile")
    ap.add_argument("--users", type=int, default=1500)
    ap.add_argument("--recall-k", type=int, default=500)
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--l1-alpha", type=float, default=0.0)
    ap.add_argument("--l1-beta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs-chunk", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from profiles_common import pool_ids, test_eval, user_hist
    from recommender.goodreads import load_goodreads, n_items
    from run_goodreads_main import SharedPenalty, sum_rows

    data = load_goodreads(str(PROC / "goodreads.npz"))
    pool = pool_ids(data)
    P = len(pool)
    ni = n_items(data)
    ptr, items_full, ratings_full = user_hist(data)
    tr = data["train"]
    seen = {}
    for split in (tr, data["valid"]):
        for u, i in zip(split["user"], split["item"]):
            seen.setdefault(int(u), set()).add(int(i))

    # 评测用户：test_eval 固定样本（与画像嵌套），协议二口径取 4-5★ 目标 ∈pool
    ev = test_eval(data, args.users)
    users, targets = ev["users"].astype(np.int64), ev["targets"].astype(np.int64)
    print(f"users={len(users)} pool={P} {time.perf_counter() - T0:.0f}s", flush=True)

    # ---- 文本矩阵（与 run_goodreads_recall 一致：title+shelves+desc）----
    meta_title, corpus = {}, {}
    for line in (PROC / "book_text.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 4:
            meta_title[parts[0]] = parts[1]
            corpus[parts[0]] = " ".join(parts[1:4])
    books = (PROC / "books.txt").read_text(encoding="utf-8").split()
    b2i = {b: i for i, b in enumerate(books)}
    corpus_vec = [corpus.get(b, "") for b in books]
    vec = TfidfVectorizer(stop_words="english", min_df=2, max_features=300_000,
                          sublinear_tf=True)
    text_matrix = vec.fit_transform(corpus_vec).tocsr()
    print(f"文本矩阵 {text_matrix.shape} {time.perf_counter() - T0:.0f}s", flush=True)

    shared = SharedPenalty(data)
    liked = defaultdict(list)
    for u, b, r in zip(tr["user"], tr["item"], tr["rating"]):
        if r >= 4:
            liked[int(u)].append(int(b))
    pool_pos = np.full(ni, -1, dtype=np.int64)
    pool_pos[pool] = np.arange(P)
    pool_text = text_matrix[pool]
    in_pool = np.zeros(ni, dtype=bool)
    in_pool[pool] = True

    # ---- 模型 ----
    from eval_pairwise_goodreads import load_model, opt_text, INSTRUCTIONS, INSTRUCTIONS_RAW
    model = load_model(args.adapter)
    item_prof = user_prof = {}
    if args.options_source == "profile":
        item_prof = json.loads((OUTP / "item_profiles.json").read_text())
        user_prof = json.loads((OUTP / "test_user_profiles.json").read_text())
    instr = INSTRUCTIONS if args.options_source == "profile" else INSTRUCTIONS_RAW
    print(f"model loaded {time.perf_counter() - T0:.0f}s", flush=True)

    k = 10
    ndcg_l1 = np.zeros(len(users))
    ndcg_l2 = np.zeros(len(users))
    for pos, u in enumerate(users):
        u = int(u)
        test_item = int(targets[pos])
        seen_u = seen.get(u, set())

        # ---- 协同召回（SharedPenalty=ItemCF-all 共享相似度）----
        collab = np.asarray(shared.score(u, pool), dtype=np.float32)
        c_top = pool[np.argsort(-collab, kind="stable")[: args.recall_k]]
        # ---- 文本召回：liked 历史的文本 profile ----
        lik = liked.get(u) or []
        t_top = np.empty(0, dtype=np.int64)
        if lik:
            lik_idx = [i for i in lik if in_pool[i]]
            if lik_idx:
                block = text_matrix[lik_idx]
                prof = csr_matrix(block.sum(axis=0))
                norm = np.sqrt(prof.multiply(prof).sum())
                if norm > 0:
                    sims = np.asarray((pool_text @ (prof / norm).T).todense()).ravel()
                    t_top = pool[np.argsort(-sims, kind="stable")[: args.recall_k]]
        cand_set, order_c = [], set()
        for it in list(c_top) + list(t_top):
            it = int(it)
            if it not in seen_u and it != test_item and it not in order_c:
                cand_set.append(it)
                order_c.add(it)
        cand = np.asarray(cand_set, dtype=np.int64)
        recalled = test_item in order_c
        if not recalled or len(cand) < 2:
            # 未召回：L1/L2 都计 0（协议二口径）
            if pos % 100 == 0:
                print(f"  {pos}/{len(users)} 未召回 ndcg={ndcg_l2[:pos + 1].mean():.4f} "
                      f"{time.perf_counter() - T0:.0f}s", flush=True)
            continue

        # ---- L1：协同分（B 分量；α/β 的 D/A 项后续可加）----
        col = pool_pos[cand]
        l1_scores = collab[col]
        order1 = np.argsort(-l1_scores, kind="stable")
        top = cand[order1[: args.topk]]

        # ---- L2：两两画像重排（top-K 全配对）----
        if args.options_source == "profile":
            state = user_prof.get(str(u))
            if state is None:
                s, e = ptr[u], ptr[u + 1]
                state = f"({e - s} books rated)"
        else:
            s, e = ptr[u], ptr[u + 1]
            lines = [f"The reader has rated {e - s} books."]
            for j in range(max(0, e - 12), e):
                rr = int(min(max(round(float(ratings_full[j])), 1), 5))
                t = meta_title.get(books[int(items_full[j])], "?")
                lines.append(f"{'★' * rr}{'☆' * (5 - rr)} {t}")
            state = "\n".join(lines)
        texts = [opt_text(int(x), item_prof,
                          lambda i: meta_title.get(books[i], books[i])) for x in top]
        nc = len(top)
        pairs = [(i, j) for i in range(nc) for j in range(i + 1, nc)]
        questions = {}
        for qi, (i, j) in enumerate(pairs):
            questions[f"q{qi}"] = {"type": "choice", "instructions": instr,
                                   "criteria": {"A": texts[i], "B": texts[j]}}
        win = np.zeros(nc, dtype=np.float32)
        qids = list(questions)
        for c in range(0, len(qids), args.pairs_chunk):
            chunk = {q: questions[q] for q in qids[c: c + args.pairs_chunk]}
            answers, _ = model.decide(state, chunk)
            for q, (i, j) in zip(qids[c: c + args.pairs_chunk], pairs[c: c + args.pairs_chunk]):
                p = answers[q]["probabilities"]
                win[i] += p.get("A", 0.5)
                win[j] += p.get("B", 0.5)
        l2_order = top[np.argsort(-win, kind="stable")]

        # ---- 指标（未召回按 0；重排后若把目标顶出 top-10 也如实计）----
        rank1 = math.inf
        if test_item in set(top.tolist()):
            rank1 = int(np.flatnonzero(top == test_item)[0]) + 1
        ndcg_l1[pos] = 1.0 / math.log2(rank1 + 1) if rank1 <= k else 0.0
        rank2 = math.inf
        if test_item in set(l2_order.tolist()):
            rank2 = int(np.flatnonzero(l2_order == test_item)[0]) + 1
        ndcg_l2[pos] = 1.0 / math.log2(rank2 + 1) if rank2 <= k else 0.0
        if pos % 100 == 0:
            print(f"  {pos}/{len(users)} l1={ndcg_l1[:pos + 1].mean():.5f} "
                  f"l2={ndcg_l2[:pos + 1].mean():.5f} {time.perf_counter() - T0:.0f}s",
                  flush=True)

    d = ndcg_l2 - ndcg_l1
    res = {"users": len(users), "recall_k": args.recall_k, "topk": args.topk,
           "options_source": args.options_source, "adapter": args.adapter or "zero-shot",
           "ndcg10_l1": float(ndcg_l1.mean()), "ndcg10_l2": float(ndcg_l2.mean()),
           "delta": float(d.mean()), "recall10_l1": float((ndcg_l1 > 0).mean()),
           "recall10_l2": float((ndcg_l2 > 0).mean())}
    from scipy import stats
    mask = (ndcg_l1 > 0) | (ndcg_l2 > 0)
    res["t_paired_delta"] = float(stats.ttest_rel(ndcg_l2[mask], ndcg_l1[mask]).statistic)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    out = args.out or (f"outputs/gr_l2_{args.options_source}_{args.users}"
                       f"_k{args.topk}{'_ft' if args.adapter else '_zs'}.json")
    Path(out).write_text(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
