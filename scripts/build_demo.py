"""生成静态 Demo 的数据。

挑一批"有戏剧性"的用户：他确实打过低分，而且只看正反馈的模型（itemcf）会把
其中一部低分片推进前十，正负画像不会。这类案例最能说明问题。

用法：
    python scripts/build_demo.py --users 12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recommender.baselines import ItemCF  # noqa: E402
from recommender.data import load_dataset, n_items  # noqa: E402
from recommender.eval import build_eval_set  # noqa: E402
from recommender.models import PNProfile  # noqa: E402
from recommender.models import WithTieBreak  # noqa: E402

DEMO_ITEMS = Path("data/processed/demo_titles.tsv")


def load_titles(pool_asins: set[str]) -> dict[str, str]:
    """从商品元数据里取标题，只保留候选池内的商品，结果缓存成 tsv。

    同一个 parent_asin 可能有多条元数据，保留标题最长的那条。
    """
    if not DEMO_ITEMS.exists():
        titles: dict[str, str] = {}
        best_len: dict[str, int] = {}
        with open("data/raw/amazon23/meta_Movies_and_TV.jsonl", encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                asin = rec.get("parent_asin")
                if asin not in pool_asins:
                    continue
                title = (rec.get("title") or "").strip()
                if len(title) > best_len.get(asin, 0):
                    titles[asin] = title[:90]
                    best_len[asin] = len(title)
        with open(DEMO_ITEMS, "w", encoding="utf-8") as fh:
            for asin, title in titles.items():
                fh.write(f"{asin}\t{title}\n")
    titles = {}
    with open(DEMO_ITEMS, encoding="utf-8") as fh:
        for line in fh:
            asin, _, title = line.partition("\t")
            titles[asin] = title.strip("\n")
    return titles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--users", type=int, default=12, help="输出多少个用户案例")
    parser.add_argument("--scan", type=int, default=3000, help="从多少个用户里挑")
    parser.add_argument("--out", default="demo/demo_data.json")
    args = parser.parse_args()

    data = load_dataset(args.processed)
    ev = build_eval_set(data, n_users=args.scan, seed=0, min_item_count=20)
    asins = Path(args.processed, "items.txt").read_text(encoding="utf-8").split()
    pool_asins = {asins[i] for i in ev["pool"]}
    titles = load_titles(pool_asins)

    itemcf = WithTieBreak(
        ItemCF(data),
        np.bincount(data["train"]["item"], minlength=n_items(data)).astype(np.float64),
    )
    pn = WithTieBreak(
        PNProfile(data, alpha=0.5),
        np.bincount(data["train"]["item"], minlength=n_items(data)).astype(np.float64),
    )
    tr = data["train"]

    cases = []
    for pos, user in enumerate(ev["users"]):
        user = int(user)
        cand = ev["items"][ev["indptr"][pos] : ev["indptr"][pos + 1]]
        neg_len = int(ev["neg_len"][pos])
        neg_items = set(cand[len(cand) - 1 - neg_len : len(cand) - 1].tolist())

        left = cand[np.argsort(-itemcf.score(user, cand), kind="stable")[:10]]
        right = cand[np.argsort(-pn.score(user, cand), kind="stable")[:10]]

        overlap_with_neg = len(set(left.tolist()) & neg_items)
        if overlap_with_neg == 0:
            continue

        history = tr["user"] == user
        rated = list(zip(tr["item"][history].tolist(), tr["rating"][history].tolist()))
        liked = [(asins[i], titles.get(asins[i], asins[i])) for i, r in rated if r >= 4][:6]
        disliked = [(asins[i], titles.get(asins[i], asins[i])) for i, r in rated if r <= 2][:4]
        if len(liked) < 2:
            continue

        def pack(items):
            out = []
            for item in items.tolist():
                out.append({
                    "asin": asins[item],
                    "title": titles.get(asins[item], asins[item]),
                    "disliked": item in neg_items,
                })
            return out

        cases.append({
            "id": f"案例 {len(cases) + 1}",
            "liked": [t for _, t in liked],
            "disliked": [t for _, t in disliked],
            "left": pack(left),
            "right": pack(right),
            "left_neg_hits": int(sum(1 for x in left.tolist() if x in neg_items)),
            "right_neg_hits": int(sum(1 for x in right.tolist() if x in neg_items)),
            "dropped": [{"title": titles.get(asins[i], asins[i])}
                        for i in left.tolist() if i not in set(right.tolist())],
        })

    # 现场展示优先挑：他喜欢过的片子里至少 3 部有标题、左栏踩雷的片子也有标题、踩雷 1–3 个
    def quality(case):
        shown = case["left"] + case["right"]
        named = sum(1 for x in shown if x["title"] != x["asin"])
        named_liked = sum(1 for t in case["liked"] if not t[:2] in ("B0", "B1", "63"))
        hits = case["left_neg_hits"]
        hit_titled = all(x["title"] != x["asin"] for x in case["left"] if x["disliked"])
        return (hit_titled, named_liked >= 3, named / len(shown) >= 0.75, 1 <= hits <= 3, -abs(hits - 2))

    cases.sort(key=quality, reverse=True)
    cases = cases[: args.users]
    for i, case in enumerate(cases):
        case["id"] = f"案例 {i + 1}"

    payload = {
        "protocol": "每个用户的候选集 = 99 个随机未交互商品 + 该用户打过 1–2 星的全部商品 + 测试项",
        "note": "左栏只用 4–5 星的正反馈；右栏在此基础上减掉与 1–2 星商品的相似度（α=0.5）",
        "cases": cases,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {out}，案例 {len(cases)} 个")
    for case in cases[:5]:
        print(f"  左栏命中低分片 {case['left_neg_hits']}，右栏 {case['right_neg_hits']}")


if __name__ == "__main__":
    main()
