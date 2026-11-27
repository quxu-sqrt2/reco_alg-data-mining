"""Goodreads 剧透子集：去重、时间切分、统计。

时间用 date_updated 作为"评论当前版本可用时间"的保守近似（不是原始发表时间）。
全局按时间切：最早的约 80% 训练、接下来 10% 验证、最后 10% 测试。
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

FMT = "%a %b %d %H:%M:%S %z %Y"


def parse_date(text: str) -> int:
    if not text:
        return 0
    try:
        return int(datetime.strptime(text, FMT).timestamp())
    except ValueError:
        return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/goodreads/reviews_spoiler_raw.json.gz")
    parser.add_argument("--out", default="data/processed_goodreads")
    parser.add_argument("--min-user-train", type=int, default=3)
    parser.add_argument("--min-book-train", type=int, default=5)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 第一遍：去重（同一用户同一本书保留 date_updated 最晚的一条）
    best: dict[tuple[str, str], tuple[int, float]] = {}
    total = bad = 0
    with gzip.open(args.input, "rt", encoding="utf-8") as fh:
        for line in fh:
            total += 1
            try:
                rec = json.loads(line)
            except Exception:
                bad += 1
                continue
            rating = rec.get("rating")
            if not isinstance(rating, (int, float)) or not (1 <= rating <= 5):
                bad += 1
                continue
            user, book = rec.get("user_id"), rec.get("book_id")
            if not user or not book:
                bad += 1
                continue
            ts = parse_date(rec.get("date_updated") or rec.get("date_added") or "")
            key = (user, book)
            prev = best.get(key)
            if prev is None or ts >= prev[0]:
                best[key] = (ts, float(rating))
    print(f"读入 {total} 行，丢弃 {bad}，去重后 {len(best)} 条", flush=True)

    keys = list(best)
    stamps = np.array([best[k][0] for k in keys], dtype=np.int64)
    ratings = np.array([best[k][1] for k in keys], dtype=np.float32)

    # 时间切分：80% / 10% / 10%
    order = np.argsort(stamps)
    n = len(order)
    i_valid = int(n * 0.8)
    i_test = int(n * 0.9)
    t_valid = stamps[order[i_valid]]
    t_test = stamps[order[i_test]]
    print(f"时间范围 {datetime.fromtimestamp(stamps.min())} ~ {datetime.fromtimestamp(stamps.max())}")
    print(f"验证起点 {datetime.fromtimestamp(t_valid)}，测试起点 {datetime.fromtimestamp(t_test)}")

    split = np.where(stamps < t_valid, 0, np.where(stamps < t_test, 1, 2))
    users = sorted({k[0] for k in keys})
    books = sorted({k[1] for k in keys})
    u2i = {u: i for i, u in enumerate(users)}
    b2i = {b: i for i, b in enumerate(books)}
    user_idx = np.array([u2i[k[0]] for k in keys], dtype=np.int32)
    book_idx = np.array([b2i[k[1]] for k in keys], dtype=np.int32)

    # 按训练集阈值过滤
    train_mask = split == 0
    user_train = np.bincount(user_idx[train_mask], minlength=len(users))
    book_train = np.bincount(book_idx[train_mask], minlength=len(books))
    keep_user = user_train >= args.min_user_train
    keep_book = book_train >= args.min_book_train
    keep = keep_user[user_idx] & keep_book[book_idx]
    print(f"过滤前 {len(keys)} 条；用户训练 ≥{args.min_user_train} 的 {keep_user.sum()} 人，"
          f"图书训练 ≥{args.min_book_train} 的 {keep_book.sum()} 本，保留 {keep.sum()} 条")

    np.savez(
        out / "goodreads.npz",
        user=user_idx[keep], book=book_idx[keep], rating=ratings[keep],
        timestamp=stamps[keep], split=split[keep],
    )
    (out / "users.txt").write_text("\n".join(users) + "\n", encoding="utf-8")
    (out / "books.txt").write_text("\n".join(books) + "\n", encoding="utf-8")

    # 统计
    r = ratings[keep]
    s = split[keep]
    print(f"\n保留后：用户 {len(users)}，图书 {len(books)}，评分 {len(r)}")
    print(f"评分分布 {dict(sorted(Counter(r.astype(int)).items()))}")
    print(f"负反馈占比 {(r <= 2).mean():.1%}，正反馈占比 {(r >= 4).mean():.1%}")
    for name, code in (("train", 0), ("valid", 1), ("test", 2)):
        m = s == code
        print(f"  {name}: {m.sum()} 条，用户 {len(np.unique(user_idx[keep][m]))}")
    tr_u = np.unique(user_idx[keep][s == 0])
    te_u = np.unique(user_idx[keep][s == 2])
    print(f"训练用户 {len(tr_u)}，测试用户 {len(te_u)}，两者都有 {len(np.intersect1d(tr_u, te_u))}")
    low_train = (r[s == 0] <= 2)
    low_user = np.unique(user_idx[keep][s == 0][low_train])
    print(f"训练集有负反馈的用户 {len(low_user)}（占训练用户 {len(low_user)/max(len(tr_u),1):.1%}）")
    print(f"写入 {out}/goodreads.npz")


if __name__ == "__main__":
    main()
