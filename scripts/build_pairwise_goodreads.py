"""Goodreads 两两 choice 训练数据（train-split LOO + 随机负例，与协议一负例分布一致）。

与 Amazon 版 build_pairwise_train_split 同构：
- 用户/target 来自 profiles_common.train_loo（target=最后一条 train 交互，∈pool）；
- 负例 = pool 随机未读（排除该用户 train 历史、≠target）；
- state = 用户画像（train 画像已剔除 target 及其书评）；options = 商品画像（0 回退预期）；
- A/B 随机；记录附 neg 供审计。
--split val 构造 val 用户对（目标=valid 期 4-5★，负例同分布）供训练期泛化监控。

    PYTHONPATH=src:scripts python scripts/build_pairwise_goodreads.py --split train
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from profiles_common import TEST_USERS, TRAIN_USERS, VAL_USERS, pool_ids, test_eval, train_loo, user_hist, val_eval

T0 = time.perf_counter()
INSTRUCTIONS = ("Based on the reader's taste profile, which of these two books would "
                "the reader enjoy more? Choose the one they'd like better.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--n-neg", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profiles-dir", default="outputs/profiles_pool")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from recommender.goodreads import load_goodreads, n_items

    data = load_goodreads("data/processed_goodreads/goodreads.npz")
    pool = pool_ids(data)
    item_prof = json.loads(Path(args.profiles_dir, "item_profiles.json").read_text())
    up_name = {"train": "train_user_profiles.json", "val": "val_user_profiles.json"}[args.split]
    user_prof = json.loads(Path(args.profiles_dir, up_name).read_text())
    ptr, items_full, _r = user_hist(data)
    meta_title = {}
    for line in (Path("data/processed_goodreads/book_text.tsv")).read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            meta_title[parts[0]] = parts[1]
    books = (Path("data/processed_goodreads/books.txt")).read_text(encoding="utf-8").split()

    def opt_text(it):
        p = item_prof.get(str(int(it)))
        if p:
            return p
        bid = books[int(it)]
        t = meta_title.get(bid, bid)
        return t

    if args.split == "train":
        users, targets = train_loo(data, TRAIN_USERS)
    else:
        ev = val_eval(data, VAL_USERS)
        users, targets = ev["users"].astype(np.int64), ev["targets"].astype(np.int64)

    out = args.out or f"outputs/pairwise_{args.split}_goodreads.jsonl"
    print(f"split={args.split} users={len(users)} n_neg={args.n_neg} "
          f"item_prof={len(item_prof)} user_prof={len(user_prof)} "
          f"{time.perf_counter() - T0:.0f}s", flush=True)

    n_fallback = written = skipped = 0
    with open(out, "w", encoding="utf-8") as fh:
        for pos in range(len(users)):
            u = int(users[pos])
            up = user_prof.get(str(u))
            if not up:
                skipped += 1
                continue
            rng_u = np.random.default_rng([args.seed, u])
            target = int(targets[pos])
            seen = set(int(x) for x in items_full[ptr[u]: ptr[u + 1]])
            draw = pool[rng_u.integers(0, len(pool), size=args.n_neg + 10)]
            bad = np.isin(draw, list(seen)) | (draw == target)
            while bad.any():
                draw[bad] = pool[rng_u.integers(0, len(pool), size=int(bad.sum()))]
                bad = np.isin(draw, list(seen)) | (draw == target)
            tp = opt_text(target)
            for neg in draw[: args.n_neg]:
                neg = int(neg)
                np_text = opt_text(neg)
                if rng_u.random() < 0.5:
                    opts, ans = [{"id": "A", "criterion": tp},
                                 {"id": "B", "criterion": np_text}], 0
                else:
                    opts, ans = [{"id": "A", "criterion": np_text},
                                 {"id": "B", "criterion": tp}], 1
                fh.write(json.dumps({"user": u, "target": target, "neg": neg,
                                     "type": "choice", "state": up,
                                     "instructions": INSTRUCTIONS,
                                     "options": opts, "answer": ans},
                                    ensure_ascii=False) + "\n")
                written += 1
            if pos % 5000 == 0:
                print(f"  {pos}/{len(users)} written={written} skipped={skipped} "
                      f"{time.perf_counter() - T0:.0f}s", flush=True)
    print(f"saved {out}: {written} pairs, skipped {skipped}, fallbacks {n_fallback} "
          f"{time.perf_counter() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
