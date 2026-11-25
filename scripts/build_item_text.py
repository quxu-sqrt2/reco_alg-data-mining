"""把商品元数据和抽样评论拼成商品文本，供内容信号使用。

输出两份，字段都是 `asin<TAB>text`：
- item_text_meta.txt     只用元数据（标题、卖点、简介、类目）
- item_text_reviews.txt  元数据 + 该商品的抽样评论正文
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def meta_text(rec: dict) -> str:
    parts = [
        rec.get("title") or "",
        rec.get("subtitle") or "",
        " ".join(rec.get("features") or []),
        " ".join(rec.get("description") or []),
        " ".join(rec.get("categories") or []),
        rec.get("main_category") or "",
    ]
    return " ".join(p.strip() for p in parts if p and p.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", default="data/raw/amazon23/meta_Movies_and_TV.jsonl")
    parser.add_argument("--reviews", default="data/raw/amazon23/reviews_sample.jsonl")
    parser.add_argument("--prefix", default="data/processed/item_text")
    parser.add_argument("--max-reviews", type=int, default=20, help="每个商品最多拼多少条评论")
    args = parser.parse_args()

    texts: dict[str, str] = {}
    with open(args.meta, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            asin = rec.get("parent_asin")
            if asin and asin not in texts:
                texts[asin] = meta_text(rec)
    print(f"元数据商品 {len(texts)} 个", flush=True)

    reviews: dict[str, list[str]] = defaultdict(list)
    with open(args.reviews, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            asin = rec.get("parent_asin")
            if asin and len(reviews[asin]) < args.max_reviews:
                body = f"{rec.get('title') or ''} {rec.get('text') or ''}".strip()
                if body:
                    reviews[asin].append(body)
    print(f"有评论的商品 {len(reviews)} 个", flush=True)

    prefix = Path(args.prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{prefix}_meta.txt", "w", encoding="utf-8") as fh:
        for asin, text in texts.items():
            fh.write(f"{asin}\t{text.replace(chr(9), ' ')}\n")
    with open(f"{prefix}_reviews.txt", "w", encoding="utf-8") as fh:
        for asin, text in texts.items():
            extra = " ".join(reviews.get(asin, []))
            fh.write(f"{asin}\t{(text + ' ' + extra).replace(chr(9), ' ')}\n")
    print(f"written: {prefix}_meta.txt, {prefix}_reviews.txt")


if __name__ == "__main__":
    main()
