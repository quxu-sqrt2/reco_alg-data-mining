"""从图书元数据里抽书名 + 简介，供文本召回通道使用。"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", default="data/raw/goodreads/books.json.gz")
    ap.add_argument("--processed", default="data/processed_goodreads")
    ap.add_argument("--out", default="data/processed_goodreads/book_text.tsv")
    args = ap.parse_args()

    proc = Path(args.processed)
    wanted = set((proc / "books.txt").read_text(encoding="utf-8").split())
    written = 0
    with gzip.open(args.books, "rt", encoding="utf-8") as src, open(args.out, "w", encoding="utf-8") as dst:
        for line in src:
            if '"book_id"' not in line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            bid = rec.get("book_id")
            if bid not in wanted:
                continue
            title = (rec.get("title") or "").strip()
            desc = (rec.get("description") or "")
            if isinstance(desc, list):
                desc = " ".join(str(x) for x in desc)
            desc = " ".join(str(desc).split())[:1200]
            genres = rec.get("popular_shelves") or []
            names = []
            if isinstance(genres, list):
                for g in genres[:8]:
                    if isinstance(g, dict):
                        names.append(str(g.get("name") or ""))
            dst.write(f"{bid}\t{title}\t{' '.join(names)}\t{desc}\n")
            written += 1
    print(f"写出 {written} 本（目标 {len(wanted)}）→ {args.out}")


if __name__ == "__main__":
    main()
