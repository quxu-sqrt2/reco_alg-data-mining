"""Goodreads 版 Demo 数据：同时收录改善与变差的案例。

按 1127.md 第 9 节要求，不能只挑成功案例。这里对每个候选用户计算
左栏（基础协同）与右栏（完整方法）的 NDCG@10 和踩雷数，按结果分成
改善 / 变差 / 持平三类，各取若干个。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recommender.aspects import tally  # noqa: E402
from recommender.goodreads import build_eval, load_goodreads, n_users  # noqa: E402
from recommender.metrics import ndcg_at_k  # noqa: E402
from recommender.models import _minmax  # noqa: E402

from run_goodreads_main import SharedPenalty  # noqa: E402


def load_titles(path: str, books_file: str) -> dict[int, str]:
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    books = Path(books_file).read_text(encoding="utf-8").split()
    return {i: raw.get(bid, f"书 #{bid}") for i, bid in enumerate(books)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed_goodreads/goodreads.npz")
    ap.add_argument("--reviews", default="data/processed_goodreads/reviews_train.jsonl")
    ap.add_argument("--titles", default="data/processed_goodreads/book_titles.json")
    ap.add_argument("--books", default="data/processed_goodreads/books.txt")
    ap.add_argument("--scan", type=int, default=4000)
    ap.add_argument("--n-improved", type=int, default=5)
    ap.add_argument("--n-worse", type=int, default=3)
    ap.add_argument("--n-flat", type=int, default=2)
    ap.add_argument("--tau", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=0.4)
    ap.add_argument("--out", default="demo_goodreads/demo_data.json")
    args = ap.parse_args()

    data = load_goodreads(args.data)
    titles = load_titles(args.titles, args.books)
    ev = build_eval(data, n_users_cap=args.scan, seed=0, min_item_count=20)
    shared = SharedPenalty(data)

    reviews = []
    evidence: dict[int, str] = {}
    for line in open(args.reviews, encoding="utf-8"):
        try:
            rec = json.loads(line)
        except Exception:
            continue
        reviews.append(rec)
        text = rec["text"]
        if len(text) > 400:
            text = text[:400] + "…"
        evidence.setdefault(rec["b"], text)

    user_mentions, book_pos, book_neg, user_item_counts, _ = tally(reviews)

    def aspect_vec(u, cand, test_item):
        own = user_item_counts.get((u, test_item)) or {}
        w = {}
        for a, c in (user_mentions.get(u) or {}).items():
            eff = c - own.get(a, 0)
            if eff > 0:
                w[a] = float(np.log1p(eff))
        total = sum(w.values())
        if not total:
            return np.zeros(len(cand)), {}
        w = {a: v / total for a, v in w.items()}
        out = np.zeros(len(cand))
        for k, x in enumerate(cand.tolist()):
            acc = 0.0
            for a, wa in w.items():
                p, n = book_pos.get(x, {}).get(a, 0), book_neg.get(x, {}).get(a, 0)
                if p + n:
                    acc += wa * (p - n) / (p + n + args.tau)
            out[k] = acc
        return out, w

    tr = data["train"]
    low_items = defaultdict(list)
    like_items = defaultdict(list)
    for u, b, r in zip(tr["user"], tr["item"], tr["rating"]):
        if r <= 2:
            low_items[int(u)].append(int(b))
        elif r >= 4:
            like_items[int(u)].append(int(b))

    improved, worse, flat = [], [], []
    for pos, u in enumerate(ev["users"]):
        u = int(u)
        if not low_items.get(u) or not user_mentions.get(u):
            continue
        cand = ev["items"][ev["indptr"][pos] : ev["indptr"][pos + 1]]
        test_item = int(ev["test_items"][pos])
        neg_len = int(ev["neg_len"][pos])
        lows = set(cand[len(cand) - 1 - neg_len : len(cand) - 1].tolist())

        b = _minmax(shared.base(u, cand))
        d = _minmax(shared.penalty(u, cand))
        a, weights = aspect_vec(u, cand, test_item)
        full = b - args.alpha * d + args.beta * a

        left = cand[np.argsort(-b, kind="stable")[:10]]
        right = cand[np.argsort(-full, kind="stable")[:10]]
        left_ndcg = ndcg_at_k(left, {test_item}, 10)
        right_ndcg = ndcg_at_k(right, {test_item}, 10)
        left_low = sum(1 for x in left.tolist() if x in lows)
        right_low = sum(1 for x in right.tolist() if x in lows)

        aspect_of = {int(x): float(a[k]) for k, x in enumerate(cand.tolist())}

        def pack(items):
            return [{"id": int(x), "title": titles.get(int(x), f"书 #{x}"),
                     "dislike": int(x) in lows,
                     "aspect": round(aspect_of[int(x)], 4)} for x in items.tolist()]

        case = {
            "id": "",
            "liked": [titles.get(x, f"书 #{x}") for x in like_items[u][:5]],
            "disliked": [titles.get(x, f"书 #{x}") for x in low_items[u][:4]],
            "aspects": [{"name": k, "w": round(v, 3)} for k, v in
                        sorted(weights.items(), key=lambda kv: -kv[1])[:3]],
            "left": pack(left),
            "right": pack(right),
            "left_ndcg": round(left_ndcg, 4),
            "right_ndcg": round(right_ndcg, 4),
            "left_low": left_low,
            "right_low": right_low,
            "diff": len(set(left.tolist()) ^ set(right.tolist())),
            "evidence": [{"title": titles.get(int(x), f"书 #{x}"),
                          "text": evidence.get(int(x), "")} for x in right[:3]],
        }
        if right_ndcg > left_ndcg + 1e-9 or (abs(right_ndcg - left_ndcg) < 1e-9 and right_low < left_low):
            improved.append(case)
        elif right_ndcg < left_ndcg - 1e-9 or (abs(right_ndcg - left_ndcg) < 1e-9 and right_low > left_low):
            worse.append(case)
        else:
            flat.append(case)

    improved.sort(key=lambda c: (c["right_ndcg"] - c["left_ndcg"], c["left_low"] - c["right_low"]), reverse=True)
    worse.sort(key=lambda c: (c["left_ndcg"] - c["right_ndcg"]), reverse=True)

    picked = ([("改善", c) for c in improved[: args.n_improved]]
              + [("变差", c) for c in worse[: args.n_worse]]
              + [("持平", c) for c in flat[: args.n_flat]])
    cases = []
    for i, (kind, c) in enumerate(picked, 1):
        c["id"] = f"案例 {i}（{kind}）"
        c["kind"] = kind
        cases.append(c)

    payload = {
        "protocol": "候选 = 99 本随机未读 + 测试期正例 + 测试期负例；左栏为基础协同，右栏加负反馈惩罚与属性匹配",
        "sampling": (f"从 {args.scan} 个测试用户中，按右栏相对左栏的变化分三类各取若干："
                     f"改善 {args.n_improved}、变差 {args.n_worse}、持平 {args.n_flat}。"
                     "三类都保留，没有只挑成功的。"),
        "settling": "属性来自用户自己的训练期评论，口碑来自全体用户的训练期评论；测试期的书不参与特征构建",
        "cases": cases,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {out}")
    print(f"候选池：改善 {len(improved)}、变差 {len(worse)}、持平 {len(flat)}")
    for c in cases:
        print(f"  {c['id']}: NDCG {c['left_ndcg']:.3f}→{c['right_ndcg']:.3f}，"
              f"踩雷 {c['left_low']}→{c['right_low']}，位置差异 {c['diff']}")


if __name__ == "__main__":
    main()
