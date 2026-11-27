"""Goodreads 版 Demo 数据：对比基础协同与完整方法，并给出属性依据。

案例挑选标准：训练期有低分、测试期有低分、且属性画像非空，
这样两栏的差异能同时体现"避开讨厌的书"和"按在意的方面排序"。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recommender.aspects import ASPECTS, tally  # noqa: E402
from recommender.goodreads import build_eval, load_goodreads, n_items, n_users  # noqa: E402
from recommender.models import _minmax  # noqa: E402

from run_goodreads_main import SharedPenalty  # noqa: E402


def load_titles(path: str, books_file: str) -> dict[int, str]:
    """book_titles.json 以 Goodreads 字符串 id 为键，这里换成内部编号。"""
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
    ap.add_argument("--users", type=int, default=8)
    ap.add_argument("--scan", type=int, default=3000)
    ap.add_argument("--tau", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=0.4)
    ap.add_argument("--out", default="demo_goodreads/demo_data.json")
    args = ap.parse_args()

    data = load_goodreads(args.data)
    titles = load_titles(args.titles, "data/processed_goodreads/books.txt")
    ev = build_eval(data, n_users_cap=args.scan, seed=0, min_item_count=20)
    shared = SharedPenalty(data)

    # 读训练评论：属性统计 + 为每本书留一条证据
    reviews = []
    evidence: dict[tuple[int, str], str] = {}
    for line in open(args.reviews, encoding="utf-8"):
        try:
            rec = json.loads(line)
        except Exception:
            continue
        reviews.append(rec)
        text = rec["text"]
        if len(text) > 400:
            text = text[:400] + "…"
        evidence.setdefault((rec["b"], "any"), text)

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
    hist = np.bincount(tr["user"], minlength=n_users(data))
    low_items = defaultdict(list)
    like_items = defaultdict(list)
    for u, b, r in zip(tr["user"], tr["item"], tr["rating"]):
        if r <= 2:
            low_items[int(u)].append(int(b))
        elif r >= 4:
            like_items[int(u)].append(int(b))

    cases = []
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

        def pack(items, score_map):
            out = []
            for x in items.tolist():
                out.append({
                    "id": x,
                    "title": titles.get(x, f"书 #{x}"),
                    "dislike": x in lows,
                    "aspect": round(float(score_map.get(x, 0.0)), 4),
                })
            return out

        left_map = {int(x): float(s) for x, s in zip(cand, a)}
        top_aspects = sorted(weights.items(), key=lambda kv: -kv[1])[:3]
        diff = len(set(left.tolist()) ^ set(right.tolist()))
        cases.append({
            "id": f"案例 {len(cases) + 1}",
            "liked": [titles.get(x, f"书 #{x}") for x in like_items[u][:5]],
            "disliked": [titles.get(x, f"书 #{x}") for x in low_items[u][:4]],
            "aspects": [{"name": k, "w": round(v, 3)} for k, v in top_aspects],
            "left": pack(left, left_map),
            "right": pack(right, left_map),
            "left_low": sum(1 for x in left.tolist() if x in lows),
            "right_low": sum(1 for x in right.tolist() if x in lows),
            "diff": diff,
            "evidence": [{"title": titles.get(int(x), f"书 #{int(x)}"),
                          "text": evidence.get((int(x), "any"), "")}
                         for x in right[:3]],
        })
        if len(cases) >= args.users * 6:
            break

    cases.sort(key=lambda c: (c["left_low"] - c["right_low"], c["diff"]), reverse=True)
    cases = cases[: args.users]
    for i, c in enumerate(cases):
        c["id"] = f"案例 {i + 1}"

    payload = {
        "protocol": "候选 = 99 本随机未读 + 测试期正例 + 测试期负例；左栏为基础协同，右栏加负反馈惩罚与属性匹配",
        "settling": "属性来自用户自己的训练期评论，口碑来自全体用户的训练期评论；测试期的书从不参与特征构建",
        "cases": cases,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {out}，案例 {len(cases)}")
    for c in cases[:3]:
        print(f"  {c['id']} 在意 {[a['name'] for a in c['aspects']]} "
              f"左栏踩雷 {c['left_low']} 右栏 {c['right_low']}")


if __name__ == "__main__":
    main()
