"""Goodreads 融合实验：S = norm(B) − α·norm(D) + β·A。

参数只在验证期选，冻结后报测试期。属性口碑用 tau 平滑，tau 也在验证集选。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recommender.aspects import ASPECTS, tally  # noqa: E402
from recommender.baselines import ItemCF, Popularity  # noqa: E402
from recommender.goodreads import build_eval, load_goodreads, n_items, n_users  # noqa: E402
from recommender.metrics import ndcg_at_k, recall_at_k  # noqa: E402
from recommender.models import WithTieBreak, _minmax  # noqa: E402

from run_goodreads_main import SharedPenalty, sum_rows  # noqa: E402


def load_reviews(path: str):
    import json as _json
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                yield _json.loads(line)
            except Exception:
                continue


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed_goodreads/goodreads.npz")
    parser.add_argument("--reviews", default="data/processed_goodreads/reviews_train.jsonl")
    parser.add_argument("--valid-users", type=int, default=3000)
    parser.add_argument("--test-users", type=int, default=6000)
    parser.add_argument("--out", default="outputs/goodreads_fusion.md")
    parser.add_argument("--aspect-source", default="lexicon", choices=["lexicon", "llm"])
    parser.add_argument("--cache", default="data/processed_goodreads/aspects_llm.jsonl")
    parser.add_argument("--user-list", default=None, help="只在这些人上比较（JSON 数组）")
    parser.add_argument("--fixed", default=None, help="固定参数 tau,alpha,beta，跳过验证集调参")
    parser.add_argument("--restrict-cache", action="store_true", help="词典版也只用 LLM 标注过的那批评论")
    args = parser.parse_args()

    t0 = time.time()
    data = load_goodreads(args.data)
    counts = np.bincount(data["train"]["item"], minlength=n_items(data)).astype(np.float64)

    if args.aspect_source == "llm":
        from recommender.aspects import tally_from_cache
        from recommender.llm import load_cache

        cache = load_cache(args.cache)
        user_mentions, book_pos, book_neg, user_item_counts, user_reviews = tally_from_cache(
            load_reviews(args.reviews), cache)
        print(f"[{time.time()-t0:.0f}s] 属性来自 LLM 缓存（{len(cache)} 条标注）", flush=True)
    else:
        filt = None
        if args.restrict_cache:
            from recommender.llm import load_cache
            filt = set(load_cache(args.cache).keys())
            print(f"词典版限制在 {len(filt)} 条已标注评论上", flush=True)
        user_mentions, book_pos, book_neg, user_item_counts, user_reviews = tally(
            load_reviews(args.reviews), key_filter=filt)
    print(f"[{time.time()-t0:.0f}s] 属性统计完成：{len(user_mentions)} 用户、{len(book_pos)} 本书", flush=True)

    shared = SharedPenalty(data)
    taus = [1.0, 3.0, 8.0]

    def aspect_vector(u: int, cand: np.ndarray, test_item: int, tau: float) -> np.ndarray:
        own = user_item_counts.get((u, test_item)) or {}
        weights = {}
        for a, c in (user_mentions.get(u) or {}).items():
            eff = c - own.get(a, 0)
            if eff > 0:
                weights[a] = float(np.log1p(eff))
        total = sum(weights.values())
        if not total:
            return np.zeros(len(cand))
        weights = {a: v / total for a, v in weights.items()}
        out = np.zeros(len(cand))
        for k, x in enumerate(cand.tolist()):
            acc = 0.0
            for a, w in weights.items():
                p, n = book_pos.get(x, {}).get(a, 0), book_neg.get(x, {}).get(a, 0)
                if x == test_item:
                    p -= own.get(a, 0) if own else 0
                if p + n:
                    acc += w * (p - n) / (p + n + tau)
            out[k] = acc
        return out

    def precompute(ev, label):
        store = []
        for pos, u in enumerate(ev["users"]):
            u = int(u)
            cand = ev["items"][ev["indptr"][pos] : ev["indptr"][pos + 1]]
            test_item = int(ev["test_items"][pos])
            neg_len = int(ev["neg_len"][pos])
            lows = set(cand[len(cand) - 1 - neg_len : len(cand) - 1].tolist())
            b = shared.base(u, cand)
            d = shared.penalty(u, cand)
            a = {tau: aspect_vector(u, cand, test_item, tau) for tau in taus}
            store.append((u, cand, test_item, lows, b, d, a))
        if args.aspect_source == "llm":
            store = [row for row in store if user_mentions.get(row[0])]
        print(f"[{time.time()-t0:.0f}s] {label} 预计算完成，{len(store)} 用户", flush=True)
        return store

    ev_valid = build_eval(data, n_users_cap=args.valid_users, seed=7, min_item_count=20, split="valid")
    ev_test = build_eval(data, n_users_cap=args.test_users, seed=0, min_item_count=20)
    if args.user_list:
        import json as _json
        wanted = set(_json.load(open(args.user_list)))
        for ev_ in (ev_valid, ev_test):
            keep = np.array([int(u) in wanted for u in ev_["users"]], dtype=bool)
            # 重建 indptr 以保持候选切片一致
            items, indptr = [], [0]
            for pos in range(len(ev_["users"])):
                if keep[pos]:
                    items.append(ev_["items"][ev_["indptr"][pos] : ev_["indptr"][pos + 1]])
                    indptr.append(indptr[-1] + len(items[-1]))
            ev_["users"] = ev_["users"][keep]
            ev_["test_items"] = ev_["test_items"][keep]
            ev_["neg_len"] = ev_["neg_len"][keep]
            ev_["items"] = np.concatenate(items).astype(np.int32) if items else np.empty(0, np.int32)
            ev_["indptr"] = np.asarray(indptr, dtype=np.int64)
    valid_store = precompute(ev_valid, "验证集")
    test_store = precompute(ev_test, "测试集")

    def mean3(triple):
        return tuple(float(np.mean(x)) for x in triple)

    def score_with(store, alpha, beta, tau):
        ndcg, rec, low = [], [], []
        for u, cand, test_item, lows, b, d, a in store:
            s = _minmax(b)
            if alpha:
                s = s - alpha * _minmax(d)
            if beta:
                s = s + beta * a[tau]
            top = cand[np.argsort(-s, kind="stable")[:10]]
            ndcg.append(ndcg_at_k(top, {test_item}, 10))
            rec.append(recall_at_k(top, {test_item}, 10))
            low.append(len(set(top.tolist()) & lows) / 10)
        return np.asarray(ndcg), np.asarray(rec), np.asarray(low)

    alphas = [0.0, 0.1, 0.2, 0.3, 0.5]
    betas = [0.0, 0.2, 0.4, 0.8]
    rows = []
    best = None
    if args.fixed:
        tau, alpha, beta = [float(x) for x in args.fixed.split(",")]
        best = ((0, 0), tau, alpha, beta, 0.0, 0.0, 0.0)
    for tau in ([] if args.fixed else taus):
        for alpha in alphas:
            for beta in betas:
                nd, rc, lw = mean3(score_with(valid_store, alpha, beta, tau))
                rows.append({"tau": tau, "alpha": alpha, "beta": beta,
                             "valid_ndcg": nd, "valid_recall": rc, "valid_low": lw})
                # 选择标准：NDCG 优先，其次低分命中更低
                key = (round(nd, 4), -lw)
                if best is None or key > best[0]:
                    best = (key, tau, alpha, beta, nd, rc, lw)
    _, tau, alpha, beta, vnd, vrc, vlw = best
    print(f"[{time.time()-t0:.0f}s] 验证集最优：τ={tau} α={alpha} β={beta} "
          f"NDCG={vnd:.4f} recall={vrc:.4f} low-hit={vlw:.4f}", flush=True)

    test_nd, test_rc, test_low = mean3(score_with(test_store, alpha, beta, tau))
    print(f"测试集：NDCG={test_nd:.4f} recall={test_rc:.4f} low-hit={test_low:.4f}", flush=True)

    # 消融 + 配对检验（相对 B）
    base_nd = score_with(test_store, 0.0, 0.0, tau)[0]
    ablations = {}
    for name, (a_, b_) in {
        "B（共享协同）": (0.0, 0.0),
        "B − αD": (alpha, 0.0),
        "B + βA": (0.0, beta),
        "B − αD + βA": (alpha, beta),
    }.items():
        nd, rc, lw = score_with(test_store, a_, b_, tau)
        d = nd - base_nd
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 1.0
        ablations[name] = {
            "ndcg": float(nd.mean()), "recall": float(rc.mean()), "low": float(lw.mean()),
            "delta": float(d.mean()), "t": float(d.mean() / se) if se else 0.0,
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("# Goodreads 融合实验\n\n")
        fh.write(f"验证 {len(ev_valid['users'])} 用户（选参数），测试 {len(ev_test['users'])} 用户。\n")
        fh.write(f"选定 τ={tau}，α={alpha}，β={beta}。\n\n")
        fh.write("| 方法 | NDCG@10 | Recall@10 | low-hit@10 | Δ vs B | 配对 t |\n")
        fh.write("| --- | --- | --- | --- | --- | --- |\n")
        for name, m in ablations.items():
            fh.write(f"| {name} | {m['ndcg']:.4f} | {m['recall']:.4f} | {m['low']:.4f} | "
                     f"{m['delta']:+.4f} | {m['t']:+.2f} |\n")
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump({"best": {"tau": tau, "alpha": alpha, "beta": beta},
                   "test": {"ndcg": test_nd, "recall": test_rc, "low": test_low},
                   "ablations": ablations, "grid": rows}, fh, ensure_ascii=False, indent=2)
    print(f"written: {out}（{time.time()-t0:.0f}s）")


if __name__ == "__main__":
    main()
