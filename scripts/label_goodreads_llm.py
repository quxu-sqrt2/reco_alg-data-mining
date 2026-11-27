"""用 LLM 标注 Goodreads 用户评论的七类属性（图书版词表）。

只标用户自己的训练期评论；商品侧口碑仍用词典统计（覆盖全量）。
结果按评论内容哈希缓存，可断点续跑。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ASPECTS = ("剧情", "人物", "节奏", "文笔", "世界观", "结局", "情感")
PROMPT = """判断每条图书评论在评价哪些方面，褒还是贬。
方面用数字：1剧情 2人物 3节奏 4文笔 5世界观 6结局 7情感。褒=1，贬=-1，没提到就不写。
只输出 JSON 数组，不要解释。格式：[{"i":1,"a":{"1":1,"3":-1}},{"i":2,"a":{}}]

评论：
{reviews}"""


def key_of(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def credentials(path: str):
    line = [l for l in open(path, encoding="utf-8") if l.strip()][-1]
    base = re.search(r"https?://[^\s，（）]+", line).group(0).rstrip("/")
    key = re.search(r"sk-[A-Za-z0-9_\-]+", line).group(0)
    if not base.endswith("/v1"):
        base += "/v1"
    return base, key


def request(base: str, key: str, model: str, chunk: list[str], timeout: int = 200) -> list[dict]:
    numbered = "\n".join(f"{i+1}. {t[:600]}" for i, t in enumerate(chunk))
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.replace("{reviews}", numbered)}],
        "temperature": 0, "max_tokens": 1200,
    }).encode()
    req = urllib.request.Request(
        base + "/chat/completions", data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    raw = data["choices"][0]["message"].get("content") or ""
    start, end = raw.find("["), raw.rfind("]")
    out = [{} for _ in chunk]
    if start < 0 or end <= start:
        return out
    try:
        items = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return out
    for item in items:
        try:
            idx = int(item.get("i")) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(chunk):
            a = item.get("a") or {}
            named = {}
            for code, name in zip(("1", "2", "3", "4", "5", "6", "7"), ASPECTS):
                if a.get(code) in (1, -1):
                    named[name] = a[code]
            out[idx] = named
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", default="data/processed_goodreads/reviews_train.jsonl")
    ap.add_argument("--users", type=int, default=1200)
    ap.add_argument("--per-user", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget", type=int, default=520)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--credentials", required=True)
    ap.add_argument("--cache", default="data/processed_goodreads/aspects_llm.jsonl")
    ap.add_argument("--user-list", default=None, help="只标这些用户（JSON 数组）")
    args = ap.parse_args()
    base, key = credentials(args.credentials)

    cache = {}
    if Path(args.cache).exists():
        for line in open(args.cache, encoding="utf-8"):
            try:
                rec = json.loads(line)
                cache[rec["k"]] = rec["a"]
            except Exception:
                continue
    print(f"缓存 {len(cache)} 条", flush=True)

    per_user: dict[int, list[str]] = {}
    with open(args.reviews, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            per_user.setdefault(rec["u"], []).append(rec["text"])
    if args.user_list:
        wanted = set(json.load(open(args.user_list)))
        eligible = [u for u in wanted if len(per_user.get(u, [])) >= args.per_user]
        eligible.sort()
    else:
        eligible = [u for u, ts in per_user.items() if len(ts) >= args.per_user]
        rng = random.Random(0)
        rng.shuffle(eligible)
        eligible = eligible[: args.users]
    picked = []
    seed_rng = random.Random(1)
    for u in eligible:
        picked.extend(seed_rng.sample(per_user[u], args.per_user))
    todo = [t for t in picked if key_of(t) not in cache]
    print(f"用户 {len(eligible)}，需标注 {len(todo)} 条", flush=True)

    chunks = [todo[i : i + 50] for i in range(0, len(todo), 50)]
    deadline = time.time() + args.budget
    done = 0

    def work(chunk):
        for _ in range(2):
            try:
                return request(base, key, args.model, chunk)
            except Exception:
                time.sleep(2)
        return [{} for _ in chunk]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(chunks), args.workers):
            wave = chunks[start : start + args.workers]
            for chunk, results in zip(wave, pool.map(work, wave)):
                with open(args.cache, "a", encoding="utf-8") as fh:
                    for text, aspects in zip(chunk, results):
                        cache[key_of(text)] = aspects
                        fh.write(json.dumps({"k": key_of(text), "a": aspects}, ensure_ascii=False) + "\n")
                done += len(chunk)
            print(f"  已标 {done}/{len(todo)}", flush=True)
            if time.time() > deadline:
                print("到达预算，重跑继续", flush=True)
                break
    print(f"本次 {done} 条，缓存合计 {len(cache)}")


if __name__ == "__main__":
    main()
