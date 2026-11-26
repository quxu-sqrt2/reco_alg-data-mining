"""用 LLM 标注一部分用户评论，结果写进缓存，可断点续跑。

只标"用户自己写的评论"：商品侧口碑仍用规则词表统计（覆盖全量，不需要 API）。

用法：
    python scripts/label_reviews_llm.py --users 4000 --per-user 3 --budget 480
重复执行会跳过已标注的评论，直到标完。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recommender.llm import LLMClient, append_cache, extract_batch, key_of, load_cache  # noqa: E402

ASPECTS = ("剧情", "演技", "节奏", "画面", "配乐", "结局", "情感")
PROMPT = """判断每条电影评论在评价哪些方面，褒还是贬。
方面用数字：1剧情 2演技 3节奏 4画面 5配乐 6结局 7情感。褒=1，贬=-1，没提到就不写。
只输出 JSON 数组，不要解释。格式：[{"i":1,"a":{"1":1,"3":-1}},{"i":2,"a":{}}]

评论：
{reviews}"""


def credentials(path: str):
    line = [l for l in open(path, encoding="utf-8") if l.strip()][-1]
    base = re.search(r"https?://[^\s，（）]+", line).group(0).rstrip("/")
    key = re.search(r"sk-[A-Za-z0-9_\-]+", line).group(0)
    if not base.endswith("/v1"):
        base += "/v1"
    return base, key


def parse(raw: str, count: int) -> list[dict]:
    start, end = raw.find("["), raw.rfind("]")
    if start < 0 or end <= start:
        return [{} for _ in range(count)]
    try:
        items = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return [{} for _ in range(count)]
    out = [{} for _ in range(count)]
    for item in items:
        try:
            idx = int(item.get("i")) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < count:
            aspects = {k: v for k, v in (item.get("a") or {}).items()}
            named = {}
            for code, name in zip(("1", "2", "3", "4", "5", "6", "7"), ASPECTS):
                if code in aspects and aspects[code] in (1, -1):
                    named[name] = aspects[code]
            out[idx] = named
    return out


def request(base: str, key: str, model: str, chunk: list[str], timeout: int = 180) -> list[dict]:
    import urllib.request

    numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(chunk))
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.replace("{reviews}", numbered)}],
        "temperature": 0,
        "max_tokens": 1200,
    }).encode()
    req = urllib.request.Request(
        base + "/chat/completions", data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    content = data["choices"][0]["message"].get("content") or ""
    return parse(content, len(chunk))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviews", default="data/raw/amazon23/reviews_sample.jsonl")
    parser.add_argument("--users", type=int, default=4000)
    parser.add_argument("--per-user", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--budget", type=int, default=480, help="本次最多跑多少秒")
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--credentials", default=None,
                        help="含 base_url 与 sk- 密钥的文本文件（取最后一行）；不填则读环境变量")
    parser.add_argument("--cache", default="data/processed/aspects_llm.jsonl")
    args = parser.parse_args()

    if args.credentials:
        base, key = credentials(args.credentials)
    else:
        import os
        base = os.environ.get("LLM_BASE_URL", "").rstrip("/")
        key = os.environ.get("LLM_API_KEY", "")
        if not base or not key:
            raise SystemExit("需要 --credentials 或 LLM_BASE_URL/LLM_API_KEY")
    cache = load_cache(args.cache)
    print(f"缓存里已有 {len(cache)} 条", flush=True)

    # 先统计每人有多少条评论，再按用户抽样
    per_user: dict[str, list[str]] = {}
    with open(args.reviews, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            uid = rec.get("user_id")
            if not uid:
                continue
            per_user.setdefault(uid, []).append(
                (f"{rec.get('title') or ''} {rec.get('text') or ''}"[:600]).strip()
            )
    eligible = [u for u, ts in per_user.items() if len(ts) >= args.per_user]
    rng = random.Random(0)
    rng.shuffle(eligible)
    eligible = eligible[: args.users]
    print(f"可选用户 {len(eligible)}（评论 ≥{args.per_user} 条）", flush=True)

    picked: list[str] = []
    for u in eligible:
        picked.extend(rng.sample(per_user[u], args.per_user))
    todo = [t for t in picked if t and key_of(t) not in cache]
    print(f"本次需要标注 {len(todo)} 条（已跳过缓存）", flush=True)

    chunks = [todo[i : i + 50] for i in range(0, len(todo), 50)]
    deadline = time.time() + args.budget
    done = 0

    def work(chunk):
        for attempt in range(2):
            try:
                return request(base, key, args.model, chunk)
            except Exception:
                time.sleep(2)
        return [{} for _ in chunk]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(chunks), args.workers):
            wave = chunks[start : start + args.workers]
            for chunk, results in zip(wave, pool.map(work, wave)):
                entries = []
                for text, aspects in zip(chunk, results):
                    cache[key_of(text)] = aspects
                    entries.append((key_of(text), aspects))
                append_cache(args.cache, entries)
                done += len(chunk)
            print(f"  已标 {done}/{len(todo)}，缓存 {len(cache)}", flush=True)
            if time.time() > deadline:
                print("到达时间预算，停止；重跑本脚本继续", flush=True)
                break
    print(f"完成：本次 {done} 条，缓存合计 {len(cache)} 条")


if __name__ == "__main__":
    main()
