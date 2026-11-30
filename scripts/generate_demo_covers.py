"""为互动 demo 的 300 本书生成封面插图（网关 /v1/images/generations）。

    PYTHONPATH=scripts python3 scripts/generate_demo_covers.py --workers 3

- 模型：网关 auto（路由到 agnes-image-2.0-flash），640x960 → 416x624 webp q80
- 输出：demo_goodreads/covers/{idx}.webp（已存在的跳过，可断点续跑）
- 失败重试 3 次（指数退避），最终缺失的 idx 打到 stderr 结尾
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:3001/v1")
API_KEY = os.environ.get("LLM_API_KEY", "")

OUT = Path("demo_goodreads/covers")
STYLE = ("Flat illustration book cover art, warm muted palette, clean composition, "
         "portrait. Completely text-free: no words, no letters, no typography, no title, no signature, no watermark, no people's faces close-up.")


def load_books():
    src = Path("demo_goodreads/reco_data.js").read_text(encoding="utf-8")
    m = re.search(r"window\.RECO\s*=\s*(\{.*\});?\s*$", src, re.S)
    return json.loads(m.group(1))["books"]


def generate(prompt, size):
    req = urllib.request.Request(
        BASE_URL.rstrip("/") + "/images/generations",
        data=json.dumps({"model": "auto", "prompt": prompt, "size": size, "n": 1}).encode(),
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=180) as r:
        d = json.loads(r.read())
    item = d["data"][0]
    if item.get("b64_json"):
        return base64.b64decode(item["b64_json"])
    url = item["url"]
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=120) as r:
        return r.read()


def one(book, size):
    idx = book["idx"]
    target = OUT / f"{idx}.webp"
    if target.exists() and target.stat().st_size > 4096:
        return idx, True, "cached"
    blurb = (book.get("en") or "")[:400]
    prompt = (f'Book cover illustration for the {book.get("groupEn", "")} novel '
              f'"{book["title"]}". Scene and mood from this blurb: "{blurb}"\n{STYLE}')
    for attempt in range(3):
        try:
            raw = generate(prompt, size)
            from PIL import Image
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            im = im.resize((416, 624), Image.LANCZOS)
            im.save(target, "WEBP", quality=80)
            return idx, True, f"{target.stat().st_size // 1024}KB"
        except Exception as e:
            if attempt == 2:
                return idx, False, str(e)[:160]
            time.sleep(5 * (attempt + 1) + random.random() * 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--size", default="640x960")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    books = load_books()
    print(f"{len(books)} 本书，{args.workers} 并发", flush=True)
    t0 = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, b, args.size): b for b in books}
        for f in __import__("concurrent.futures", fromlist=["as_completed"]).as_completed(futs):
            b = futs[f]
            idx, ok, note = f.result()
            done += 1
            if done % 10 == 0 or not ok:
                print(f"[{done}/{len(books)}] idx={idx} {'OK' if ok else 'FAIL'} {note} "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
            if not ok:
                print(f"FAILED idx={idx} {b['title']}: {note}", flush=True)
    print(f"完成 {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
