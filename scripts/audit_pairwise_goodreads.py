"""Goodreads 两两 choice 数据审计（与 Amazon 版 audit_pairwise_data 同构）。

检查：state==用户画像、选项与商品画像一致（target/neg 各恰一次）、answer 指向
target、A/B∈[0.45,0.55]、neg≠target 且未读、instructions 一致、画像回退计数。

    PYTHONPATH=src:scripts python scripts/audit_pairwise_goodreads.py \
        --data outputs/pairwise_train_goodreads.jsonl --check 3000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from profiles_common import user_hist

T0 = time.perf_counter()
INSTRUCTIONS = ("Based on the reader's taste profile, which of these two books would "
                "the reader enjoy more? Choose the one they'd like better.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="outputs/pairwise_train_goodreads.jsonl")
    ap.add_argument("--profiles-dir", default="outputs/profiles_pool")
    ap.add_argument("--user-file", default="train_user_profiles.json")
    ap.add_argument("--check", type=int, default=3000)
    args = ap.parse_args()

    from recommender.goodreads import load_goodreads

    item_prof = json.loads(Path(args.profiles_dir, "item_profiles.json").read_text())
    user_prof = json.loads(Path(args.profiles_dir, args.user_file).read_text())
    data = load_goodreads("data/processed_goodreads/goodreads.npz")
    meta_title = {}
    for line in (Path("data/processed_goodreads/book_text.tsv")).read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            meta_title[parts[0]] = parts[1]
    books = (Path("data/processed_goodreads/books.txt")).read_text(encoding="utf-8").split()
    ptr, items_full, _r = user_hist(data)

    def fb_text(it):
        return meta_title.get(books[int(it)], books[int(it)])

    recs = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    print(f"records={len(recs)} {time.perf_counter() - T0:.0f}s", flush=True)

    errors = []
    n_ab_a = n_state_mismatch = n_opt_mismatch = n_answer_bad = 0
    n_instr_bad = n_neg_bad = n_opt_fallback = 0
    seen_cache = {}

    def user_seen(u):
        if u not in seen_cache:
            seen_cache[u] = set(int(x) for x in items_full[ptr[u]: ptr[u + 1]])
        return seen_cache[u]

    rng = np.random.default_rng(0)
    deep = set(rng.choice(len(recs), size=min(args.check, len(recs)), replace=False).tolist())

    for i, rec in enumerate(recs):
        opts = rec.get("options")
        if (rec.get("type") != "choice" or not isinstance(opts, list) or len(opts) != 2
                or "answer" not in rec or "state" not in rec):
            errors.append((i, "structure"))
            continue
        if i in deep:
            u = int(rec["user"])
            tgt, neg = int(rec["target"]), int(rec.get("neg", -1))
            up = user_prof.get(str(u))
            if up is None or rec["state"] != up:
                n_state_mismatch += 1
                errors.append((i, "state!=user_profile"))
            tp = item_prof.get(str(tgt))
            if tp is None:
                n_opt_fallback += 1
                tp = fb_text(tgt)
            npf = item_prof.get(str(neg))
            if npf is None:
                n_opt_fallback += 1
                npf = fb_text(neg)
            texts = [opts[0]["criterion"], opts[1]["criterion"]]
            pos_t = 0 if texts[0] == tp else 1 if texts[1] == tp else -1
            pos_n = 0 if texts[0] == npf else 1 if texts[1] == npf else -1
            if pos_t < 0 or pos_n < 0 or pos_t == pos_n:
                n_opt_mismatch += 1
                errors.append((i, "option_text_mismatch"))
            else:
                if rec["answer"] != pos_t:
                    n_answer_bad += 1
                    errors.append((i, "answer!=target_pos"))
                if pos_t == 0:
                    n_ab_a += 1
            if rec["instructions"] != INSTRUCTIONS:
                n_instr_bad += 1
                errors.append((i, "instructions"))
            if neg == tgt or neg in user_seen(u):
                n_neg_bad += 1
                errors.append((i, "neg_seen_or_eq_target"))

    n_deep = len(deep)
    ab = n_ab_a / max(1, n_deep)
    print(f"深检 {n_deep} 条: state不一致={n_state_mismatch} 选项不一致={n_opt_mismatch} "
          f"answer错={n_answer_bad} instructions={n_instr_bad} neg非法={n_neg_bad} "
          f"A位={ab:.3f} option回退={n_opt_fallback}/{2 * n_deep}")
    if ab < 0.45 or ab > 0.55:
        errors.append((-1, f"AB imbalance {ab:.3f}"))
    if errors:
        print(f"FAIL: {len(errors)} 处失败（样例: {errors[:10]}）")
        sys.exit(1)
    print("AUDIT PASS ✓")


if __name__ == "__main__":
    main()
