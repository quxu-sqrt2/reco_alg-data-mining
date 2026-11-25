"""从 8.4 GB 的评论文件里按字节区间抽样，只保留候选池内商品的评论。

整份文件下载要 50 分钟，用 Range 请求取若干等距区间，得到一个近似随机的
评论样本。区间边界可能切断整行，解析失败的行直接丢弃。

用法：
    python scripts/sample_reviews.py --ranges 8 --mb 100
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

BASE = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/"
    "raw/review_categories/Movies_and_TV.jsonl"
)
TOTAL = 8391445499
KEEP = ("user_id", "parent_asin", "rating", "timestamp", "title", "text")


def fetch(start: int, length: int) -> bytes | None:
    """单个区间取不到就跳过，HF 的 CDN 偶发 SSL 断连。"""
    end = min(start + length, TOTAL) - 1
    for attempt in range(3):
        out = subprocess.run(
            [
                "curl",
                "-sL",
                "--retry",
                "2",
                "--retry-delay",
                "3",
                "--max-time",
                "240",
                "-r",
                f"{start}-{end}",
                BASE,
            ],
            capture_output=True,
        )
        if out.returncode == 0 and out.stdout:
            return out.stdout
        print(f"  区间 {start} 第 {attempt + 1} 次失败：curl {out.returncode}", flush=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranges", type=int, default=8)
    parser.add_argument("--mb", type=int, default=100)
    parser.add_argument("--items", default="data/processed/items.txt")
    parser.add_argument("--out", default="data/raw/amazon23/reviews_sample.jsonl")
    args = parser.parse_args()

    pool = {line.strip() for line in Path(args.items).read_text(encoding="utf-8").splitlines()}
    chunk = args.mb * 1024 * 1024
    kept = users = items = total = 0

    with open(args.out, "w", encoding="utf-8") as fh:
        for idx in range(args.ranges):
            start = idx * (TOTAL // args.ranges)
            blob = fetch(start, chunk)
            if blob is None:
                print(f"区间 {idx}: 跳过", flush=True)
                continue
            touched_users, touched_items = set(), set()
            seen_pool = set()
            for raw in blob.split(b"\n")[1 if idx else 0 :]:
                total += 1
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                asin = rec.get("parent_asin")
                if asin not in pool:
                    continue
                kept += 1
                touched_users.add(rec["user_id"])
                touched_items.add(asin)
                seen_pool.add(asin)
                fh.write(json.dumps({k: rec.get(k) for k in KEEP}, ensure_ascii=False) + "\n")
            users += len(touched_users)
            items += len(seen_pool)
            print(f"区间 {idx}: 解析 {total} 行，保留 {kept} 条，涉及商品 {len(seen_pool)}", flush=True)

    print(f"总计：保留 {kept} 条评论，商品 {items} 个，用户 {users} 人次")


if __name__ == "__main__":
    main()
