"""从 books.json.gz + authors 文件提取结构化元数据（系列/作者/年份）。

输出 book_meta.json: {book_idx: {"title", "authors": [name], "series": name,
"series_pos": int|None, "year": int|None}}
系列解析双通道：series 字段（ID）+ 标题括号模式 "(Series Name, #N)"。

    PYTHONPATH=src:scripts python scripts/extract_book_meta.py
"""
from __future__ import annotations

import gzip
import json
import re
import time
from pathlib import Path

T0 = time.perf_counter()
PROC = Path("data/processed_goodreads")
RAW = Path("data/raw/goodreads")

SERIES_PAT = re.compile(r"\(([^()]+?),\s*#(\d+(?:\.\d+)?)\s*\)\s*$")
SERIES_PAT2 = re.compile(r"\(([^()]+?)\s+[Bb]ook\s+(\d+(?:\.\d+)?)\)\s*$")


def main() -> None:
    books = (PROC / "books.txt").read_text(encoding="utf-8").split()
    b2i = {b: i for i, b in enumerate(books)}

    # 作者 ID → 名字
    author_names = {}
    apath = RAW / "goodreads_book_authors.json.gz"
    if apath.exists():
        with gzip.open(apath, "rt", encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                aid = rec.get("author_id")
                name = (rec.get("name") or "").strip()
                if aid and name:
                    author_names[str(aid)] = name
    print(f"authors: {len(author_names)} {time.perf_counter() - T0:.0f}s", flush=True)

    meta = {}
    n_series = n_author = 0
    with gzip.open(RAW / "books.json.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            if '"book_id"' not in line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            bid = rec.get("book_id")
            idx = b2i.get(bid)
            if idx is None:
                continue
            title = (rec.get("title") or "").strip()
            authors = [author_names.get(str(a.get("author_id")), "")
                       for a in (rec.get("authors") or []) if isinstance(a, dict)]
            authors = [a for a in authors if a]
            series_name, series_pos = None, None
            for pat in (SERIES_PAT, SERIES_PAT2):
                m = pat.search(title)
                if m:
                    series_name = m.group(1).strip()
                    try:
                        series_pos = float(m.group(2))
                        if series_pos == int(series_pos):
                            series_pos = int(series_pos)
                    except ValueError:
                        series_pos = None
                    break
            if series_name is None and rec.get("series"):
                series_name = f"series-{rec['series'][0]}"  # ID 占位（无名字文件时）
            year = rec.get("publication_year")
            meta[idx] = {"title": title, "authors": authors,
                         "series": series_name, "series_pos": series_pos,
                         "year": year if isinstance(year, int) else None}
            n_series += series_name is not None
            n_author += bool(authors)
    Path(PROC / "book_meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    print(f"books={len(meta)} 有系列={n_series} ({n_series/len(meta):.1%}) "
          f"有作者={n_author} ({n_author/len(meta):.1%}) {time.perf_counter() - T0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
