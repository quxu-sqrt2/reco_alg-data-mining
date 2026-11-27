"""从原始 gz 里抽出训练期交互对应的评论正文，供属性抽取使用。

只保留 npz 里 split==0 的 (user, book)，同一对重复出现时取第一条。
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/goodreads/reviews_spoiler_raw.json.gz")
    parser.add_argument("--processed", default="data/processed_goodreads")
    parser.add_argument("--out", default="data/processed_goodreads/reviews_train.jsonl")
    args = parser.parse_args()

    proc = Path(args.processed)
    with np.load(proc / "goodreads.npz") as z:
        split, user, book, rating, stamp = z["split"], z["user"], z["book"], z["rating"], z["timestamp"]
    users = (proc / "users.txt").read_text(encoding="utf-8").split()
    books = (proc / "books.txt").read_text(encoding="utf-8").split()
    u2i = {u: i for i, u in enumerate(users)}
    b2i = {b: i for i, b in enumerate(books)}
    n_book = len(books)

    train = split == 0
    keys = set((user[train].astype(np.int64) * n_book + book[train]).tolist())
    print(f"训练期交互 {len(keys)} 条", flush=True)

    found = 0
    written = 0
    seen = set()
    with gzip.open(args.input, "rt", encoding="utf-8") as src, open(args.out, "w", encoding="utf-8") as dst:
        for line in src:
            found += 1
            try:
                rec = json.loads(line)
            except Exception:
                continue
            ui = u2i.get(rec.get("user_id"))
            bi = b2i.get(rec.get("book_id"))
            if ui is None or bi is None:
                continue
            key = ui * n_book + bi
            if key not in keys or key in seen:
                continue
            seen.add(key)
            r = rec.get("rating")
            text = (rec.get("review_text") or "").strip()
            if not isinstance(r, (int, float)) or not text:
                continue
            dst.write(json.dumps({
                "u": ui, "b": bi, "rating": float(r),
                "date_updated": rec.get("date_updated") or "",
                "text": text[:1200],
            }, ensure_ascii=False) + "\n")
            written += 1
    print(f"扫描 {found} 行，写出 {written} 条训练评论 → {args.out}")


if __name__ == "__main__":
    main()
