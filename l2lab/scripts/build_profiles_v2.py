"""Goodreads 统一画像生成：pool 商品（书）+ train(LOO 掩码)/val/test 用户。

比 Amazon 版更富的数据：Goodreads 有训练期评论正文（reviews_train.jsonl）。
- 商品画像：书名 + shelves + 简介 + 至多 4 条训练期书评（280 字），
  排除 train-LOO 用户对自己 target 书的评论（防标签泄漏）。
- 用户画像：评分统计 + 最近 15 条历史（★+书名+画像上下文）+ 至多 2 条自己的
  4-5★ 书评摘录 + 1 条低分书评摘录；train 用户剔除 target 书的一切痕迹。
- val/test 用户只用训练期数据（valid/test 目标在未来，天然无泄漏）。

    PYTHONPATH=src:scripts:.venv/bin/python scripts/build_profiles_v2.py --stage items
    ... --stage users --split train|val|test
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from gateway_llm import chat_batch
from profiles_common import (SEED, TEST_USERS, TRAIN_USERS, VAL_USERS,
                             loo_exclude_pairs, test_eval, train_loo, user_hist,
                             val_eval)

T0 = time.perf_counter()
PROC = Path("data/processed_goodreads")
OUT = Path("outputs/profiles_pool")

ITEM_PROMPT = """Analyze this book and output a JSON object with keys:
- "genre": primary genre(s)
- "themes": concrete subjects/motifs
- "tone": style/mood, e.g. "dark and literary", "light and humorous"
- "plot": one-sentence premise (no spoilers)
Base it on the title, description and reader reviews. No star ratings or review counts. Output ONLY the JSON object.

Book:
{body}"""

USER_PROMPT = """Analyze this reader's reading history and output a JSON object with keys:
- "loves": the genres/themes/styles they rate highest (concrete)
- "dislikes": genres/themes they rate low, or "none clear"
- "pattern": one sentence on what unites their favorite books
Look for what distinguishes their 5-star books from their low-rated ones. Output ONLY the JSON object.

Reader's history (oldest to most recent):
{body}"""


def robust_parse(text):
    """最后一个平衡 {...}；thinking 泄漏防御。"""
    if not text:
        return None
    if "<think>" in text:
        text = text.split("</think>")[-1]
    end = text.rfind("}")
    depth, start = 0, -1
    for i in range(end, -1, -1):
        c = text[i]
        if c == "}":
            depth += 1
        elif c == "{":
            depth -= 1
            if depth == 0:
                start = i
                break
    if start < 0:
        return None
    try:
        return json.loads(text[start: end + 1])
    except json.JSONDecodeError:
        return None


def _s(v):
    if isinstance(v, list):
        return ", ".join(str(x).strip() for x in v if str(x).strip())
    return str(v).strip()


def item_profile(text):
    obj = robust_parse(text)
    if not obj:
        return None
    g, th, to, pl = (_s(obj.get(k, "")) for k in ("genre", "themes", "tone", "plot"))
    parts = []
    if g:
        parts.append(f"Genre: {g}.")
    if pl:
        parts.append(f"Plot: {pl}.")
    if th:
        parts.append(f"Themes: {th}.")
    if to:
        parts.append(f"Tone: {to}.")
    return " ".join(parts) if parts else None


def user_profile(text):
    obj = robust_parse(text)
    if not obj:
        return None
    loves, dis, pat = (_s(obj.get(k, "")) for k in ("loves", "dislikes", "pattern"))
    parts = []
    if loves:
        parts.append(f"Loves: {loves}.")
    if dis and dis.lower() not in ("none clear", "none", "n/a", "none observed"):
        parts.append(f"Dislikes: {dis}.")
    if pat:
        parts.append(f"Taste: {pat}")
    return " ".join(parts) if parts else None


def load_meta():
    """book_text.tsv → {book_idx: (title, shelves, desc)}；books.txt 索引。"""
    books = (PROC / "books.txt").read_text(encoding="utf-8").split()
    b2i = {b: i for i, b in enumerate(books)}
    meta = {}
    for line in (PROC / "book_text.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 4:
            continue
        idx = b2i.get(parts[0])
        if idx is not None:
            meta[idx] = (parts[1], parts[2], parts[3])
    return meta, books


def load_reviews():
    """reviews_train.jsonl → (reviews_by_book, own_snippets)。

    reviews_by_book[b] = [(user_idx, text280)]（前 6 条）；
    own_snippets[u] = [(book_idx, rating, text300)]（4-5★ 取 3 条 + ≤2★ 取 1 条）。
    """
    from collections import defaultdict

    rb, own = defaultdict(list), defaultdict(list)
    with open(PROC / "reviews_train.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            u, b, r, t = rec["u"], rec["b"], rec["rating"], rec["text"]
            if len(rb[b]) < 6:
                rb[b].append((u, t[:280]))
            if r >= 4:
                if sum(1 for _, rr, _ in own[u] if rr >= 4) < 3:
                    own[u].append((b, r, t[:300]))
            elif r <= 2:
                if sum(1 for _, rr, _ in own[u] if rr <= 2) < 1:
                    own[u].append((b, r, t[:300]))
    return rb, own


def item_body(idx, meta, rb, exclude_pairs):
    title, shelves, desc = meta.get(idx, ("", "", ""))
    parts = [f"Title: {title}" if title else "(title unknown)"]
    if shelves:
        parts.append(f"Shelves: {shelves}")
    if desc:
        parts.append(f"Description: {desc[:400]}")
    revs = [(u, t) for u, t in rb.get(idx, []) if (u, idx) not in exclude_pairs]
    if revs:
        parts.append("Reader reviews:\n" + "\n".join(f"- {t}" for _, t in revs[:4]))
    return "\n".join(parts)


def user_body(hist_items, hist_ratings, meta, item_prof, own, uid, max_items=15,
              exclude_book=None):
    lines = []
    n = len(hist_items)
    r = hist_ratings
    avg = float(r.mean()) if n else 0.0
    n5 = float((r >= 5).mean()) if n else 0.0
    n12 = float((r <= 2).mean()) if n else 0.0
    lines.append(f"({n} books rated, average {avg:.1f}/5, {n5:.0%} 5-star, {n12:.0%} 1-2-star)")
    for k in range(max(0, n - max_items), n):
        it = int(hist_items[k])
        rr = min(max(int(round(float(hist_ratings[k]))), 1), 5)
        title = meta.get(it, ("", "", ""))[0] or "(title unknown)"
        ctx = item_prof.get(str(it), "")
        if not ctx:
            ctx = meta.get(it, ("", "", ""))[2][:140]
        stars = "★" * rr + "☆" * (5 - rr)
        lines.append(f"{stars} {title} — {ctx}" if ctx else f"{stars} {title}")
    snippets = [s for s in own.get(uid, []) if s[0] != exclude_book]
    hi = [s for s in snippets if s[1] >= 4][:2]
    lo = [s for s in snippets if s[1] <= 2][:1]
    for b, rr, t in hi:
        title = meta.get(b, ("", "", ""))[0] or "(title unknown)"
        lines.append(f"Own review (rated {rr:.0f}★) of {title}: \"{t}\"")
    for b, rr, t in lo:
        title = meta.get(b, ("", "", ""))[0] or "(title unknown)"
        lines.append(f"Own review (rated {rr:.0f}★) of {title}: \"{t}\"")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["items", "users"], required=True)
    ap.add_argument("--split", choices=["train", "val", "test", "valid_v2", "test_v2"],
                    default="train")
    ap.add_argument("--v2-cap", type=int, default=2000, help="v2 评测用户抽样上限（0=全部）")
    ap.add_argument("--catalog-all", action="store_true",
                    help="商品画像覆盖 v2 全库目录（训练期出现的全部 23,551 本）而非 pool>=20")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    from recommender.goodreads import load_goodreads, n_items

    data = load_goodreads(str(PROC / "goodreads.npz"))
    meta, _books = load_meta()
    rb, own = load_reviews()
    exclude_pairs = loo_exclude_pairs(data)
    ptr, items_full, ratings_full = user_hist(data)
    print(f"stage={args.stage} split={args.split} meta={len(meta)} "
          f"books_with_reviews={len(rb)} {time.perf_counter() - T0:.0f}s", flush=True)

    if args.stage == "items":
        if args.catalog_all:
            pool = np.flatnonzero(np.bincount(data["train"]["item"],
                                              minlength=n_items(data)) > 0)  # v2 全库目录
        else:
            pool = np.flatnonzero(np.bincount(data["train"]["item"],
                                              minlength=n_items(data)) >= 20)
        ip_path = OUT / "item_profiles.json"
        prof = json.loads(ip_path.read_text()) if ip_path.exists() else {}
        passes = [("a", False, 900), ("b", False, 900), ("c", None, 1800)]
        for pass_i, (sfx, think, mt) in enumerate(passes):
            todo = [int(x) for x in pool if str(int(x)) not in prof]
            if not todo:
                break
            reqs = [(f"item_v7g{sfx}_{x}",
                     [{"role": "user", "content": ITEM_PROMPT.format(
                         body=item_body(x, meta, rb, exclude_pairs))}]) for x in todo]
            print(f"[items 第{pass_i + 1}轮] {len(todo)} 条...", flush=True)
            t1 = time.perf_counter()
            out = chat_batch(reqs, workers=args.workers, max_tokens=mt,
                             temperature=0.3, thinking=think)
            got = 0
            for x in todo:
                p = item_profile(out.get(f"item_v7g{sfx}_{x}"))
                if p:
                    prof[str(x)] = p
                    got += 1
            (OUT / "item_profiles.json").write_text(json.dumps(prof, ensure_ascii=False))
            print(f"  成功{got}/{len(todo)}，{got / (time.perf_counter() - t1) * 60:.0f}/min，"
                  f"累计{len(prof)}/{len(pool)}", flush=True)
        print(f"商品画像完成: {len(prof)}/{len(pool)}", flush=True)
        return

    # ---- 用户画像 ----
    item_prof = json.loads((OUT / "item_profiles.json").read_text())
    mdata = data
    if args.split == "train":
        users, targets = train_loo(data, TRAIN_USERS)
        ex_book = {int(u): int(t) for u, t in zip(users, targets)}  # LOO 掩码
    elif args.split == "val":
        ev = val_eval(data, VAL_USERS)
        users, ex_book = ev["users"], {}
    elif args.split == "test":
        ev = test_eval(data, TEST_USERS)
        users, ex_book = ev["users"], {}
    elif args.split == "valid_v2":
        from recommender.ranking import catalog_eval
        users = catalog_eval(data, "valid", cap=args.v2_cap or None)["users"].astype(np.int64)
        ex_book = {}  # train 上下文（catalog_eval 已按协议屏蔽）
    else:  # test_v2：train+valid 上下文（与协议 v2 的已读屏蔽一致）
        from recommender.ranking import catalog_eval
        users = catalog_eval(data, "test", cap=6000)["users"].astype(np.int64)
        ex_book = {}
        mdata = dict(data)
        mdata["train"] = {k: np.concatenate([data["train"][k], data["valid"][k]])
                          for k in data["train"]}
    ptr, items_full, ratings_full = user_hist(mdata)
    up_path = OUT / f"{args.split}_user_profiles.json"
    prof = json.loads(up_path.read_text()) if up_path.exists() else {}
    print(f"users={len(users)} item_ctx={len(item_prof)}", flush=True)
    passes = [("a", False, 900), ("b", False, 900), ("c", None, 1600)]
    for pass_i, (sfx, think, mt) in enumerate(passes):
        todo = [int(u) for u in users if str(int(u)) not in prof]
        if not todo:
            break
        reqs = []
        for u in todo:
            s, e = ptr[u], ptr[u + 1]
            body = user_body(items_full[s:e], ratings_full[s:e], meta, item_prof,
                             own, u, exclude_book=ex_book.get(int(u)))
            reqs.append((f"user_v7g{args.split}{sfx}_{u}",
                         [{"role": "user", "content": USER_PROMPT.format(body=body)}]))
        print(f"[{args.split} 第{pass_i + 1}轮] {len(todo)} 条...", flush=True)
        t1 = time.perf_counter()
        out = chat_batch(reqs, workers=args.workers, max_tokens=mt,
                         temperature=0.3, thinking=think)
        got = 0
        for u in todo:
            p = user_profile(out.get(f"user_v7g{args.split}{sfx}_{int(u)}"))
            if p:
                prof[str(u)] = p
                got += 1
        up_path.write_text(json.dumps(prof, ensure_ascii=False))
        print(f"  成功{got}/{len(todo)}，累计{len(prof)}/{len(users)}", flush=True)
    print(f"用户画像完成: {len(prof)}/{len(users)}", flush=True)


if __name__ == "__main__":
    main()
