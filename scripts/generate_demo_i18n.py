"""为互动 demo 的 300 本书生成中英双语书名 + 中文简介（网关 chat 批量）。

    PYTHONPATH=scripts python3 scripts/generate_demo_i18n.py --workers 2 --model glm-4.7-flash

- 每批 10 本，输出 {"items":[{"idx","zh_title","zh_intro"}]}，批级磁盘缓存（outputs/i18n_batches/）
- 终稿写 demo_goodreads/i18n.js（window.RECO_I18N，file:// 双击也能用）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:3001/v1")
API_KEY = os.environ.get("LLM_API_KEY", "")

CACHE = Path("outputs/i18n_batches")


def load_books():
    src = Path("demo_goodreads/reco_data.js").read_text(encoding="utf-8")
    m = re.search(r"window\.RECO\s*=\s*(\{.*\});?\s*$", src, re.S)
    return json.loads(m.group(1))["books"]


def chat(model, prompt):
    req = urllib.request.Request(
        BASE_URL.rstrip("/") + "/chat/completions",
        data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                         "temperature": 0.3}).encode(),
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"]


def parse_items(text):
    m = re.search(r"\{[\s\S]*\}", text)
    obj = json.loads(m.group(0))
    items = obj.get("items", obj if isinstance(obj, list) else None)
    if not isinstance(items, list):
        raise ValueError("no items array")
    return items


PROMPT = """你在为中文读者本地化一批图书。对下面每本书输出一条 JSON：
{{"idx": 数字, "zh_title": "中文书名", "zh_intro": "中文简介"}}
要求：
- zh_title：知名作品用通行中译名（如 Harry Potter and the Sorcerer's Stone → 哈利·波特与魔法石），否则自然直译；不要书名号、不要英文。
- zh_intro：依据英文简介改写 2–3 句，60–110 字，客观、不剧透结局。
- 整体返回一个 JSON 对象 {{"items": [...]}}，覆盖全部输入，不多不少。

图书清单（JSON）：
{batch}"""


def one_batch(model, books, bi):
    cache = CACHE / f"batch_{bi:03d}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    payload = [{"idx": b["idx"], "title": b["title"], "genre": b.get("groupEn", ""),
                "blurb": (b.get("en") or "")[:600]} for b in books]
    last_err = None
    for attempt in range(4):
        try:
            items = parse_items(chat(model, PROMPT.format(batch=json.dumps(payload, ensure_ascii=False))))
            got = {int(x["idx"]) for x in items}
            want = {b["idx"] for b in books}
            if got != want:
                raise ValueError(f"idx 集合不符 {sorted(want - got)}")
            for x in items:
                assert x["zh_title"].strip() and x["zh_intro"].strip()
            cache.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
            return items
        except Exception as e:
            last_err = e
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"batch {bi} 最终失败: {last_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--batch", type=int, default=10)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    books = load_books()
    batches = [books[i:i + args.batch] for i in range(0, len(books), args.batch)]
    t0 = time.perf_counter()
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one_batch, args.model, b, i): i for i, b in enumerate(batches)}
        for f in __import__("concurrent.futures", fromlist=["as_completed"]).as_completed(futs):
            bi = futs[f]
            items = f.result()
            for x in items:
                results[int(x["idx"])] = {"zh_title": x["zh_title"], "zh_intro": x["zh_intro"]}
            print(f"batch {bi} OK ({len(results)}/{len(books)}) {time.perf_counter() - t0:.0f}s",
                  flush=True)
    out = {str(i): results[i] for i in sorted(results)}
    js = "window.RECO_I18N = " + json.dumps(out, ensure_ascii=False) + ";\n"
    Path("demo_goodreads/i18n.js").write_text(js, encoding="utf-8")
    print(f"写入 demo_goodreads/i18n.js：{len(out)} 条 {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
