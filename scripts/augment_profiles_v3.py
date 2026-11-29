"""画像 v3 增强：确定性元数据注入（系列/作者/阅读模式），无需 LLM。

- 商品：item_profile_v3 = "Series: X #N. By Author." + 原 LLM 画像
- 用户：阅读模式卡（系列 ≥2 本、作者 ≥2 本、最近 3 本）+ 原 LLM 画像
输出 *_v3.json，与原版并存。

    PYTHONPATH=src:scripts python scripts/augment_profiles_v3.py
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

T0 = time.perf_counter()
PROC = Path("data/processed_goodreads")
OUTP = Path("outputs/profiles_pool")


def main() -> None:
    meta = json.loads((PROC / "book_meta.json").read_text())
    meta = {int(k): v for k, v in meta.items()}
    print(f"meta={len(meta)} {time.perf_counter() - T0:.0f}s", flush=True)

    # ---- 商品画像 v3 ----
    ip = json.loads((OUTP / "item_profiles.json").read_text())
    ip3 = {}
    for k, v in ip.items():
        it = int(k)
        m = meta.get(it, {})
        prefix = []
        if m.get("series"):
            pos = m.get("series_pos")
            prefix.append(f"Series: {m['series']}" + (f" #{pos}." if pos else "."))
        if m.get("authors"):
            prefix.append(f"By {', '.join(m['authors'][:2])}.")
        ip3[k] = (" ".join(prefix) + " " + v) if prefix else v
    (OUTP / "item_profiles_v3.json").write_text(json.dumps(ip3, ensure_ascii=False))
    n_s = sum(1 for v in ip3.values() if v.startswith("Series:"))
    print(f"item_profiles_v3: {len(ip3)} 条，含系列前缀 {n_s} ({n_s/len(ip3):.1%})",
          flush=True)

    # ---- 用户阅读模式卡 ----
    from recommender.goodreads import load_goodreads
    from profiles_common import user_hist
    data = load_goodreads(str(PROC / "goodreads.npz"))
    ptr, items_full, ratings_full = user_hist(data)

    def pattern_card(u):
        s, e = ptr[u], ptr[u + 1]
        items = [int(x) for x in items_full[s:e]]
        ratings = ratings_full[s:e]
        series_count: Counter = Counter()
        series_latest: dict[str, float] = {}
        author_count: Counter = Counter()
        for it, r in zip(items, ratings):
            m = meta.get(it)
            if not m:
                continue
            if m.get("series"):
                series_count[m["series"]] += 1
                if m.get("series_pos"):
                    series_latest[m["series"]] = max(
                        series_latest.get(m["series"], 0), m["series_pos"])
            for a in m.get("authors", []):
                author_count[a] += 1
        parts = []
        top_series = [(s, c) for s, c in series_count.most_common(5) if c >= 2]
        if top_series:
            desc = ", ".join(f"{s} (#1-{int(series_latest[s]) if series_latest.get(s) else '?'}"
                             f", {c} books)" for s, c in top_series[:3])
            parts.append(f"Reads series: {desc}.")
        top_authors = [(a, c) for a, c in author_count.most_common(5) if c >= 2]
        if top_authors:
            parts.append("Follows authors: "
                         + ", ".join(f"{a} ({c})" for a, c in top_authors[:3]) + ".")
        recent = items[-3:]
        if recent:
            rt = [meta.get(it, {}).get("title", "?")[:40] for it in recent]
            rr = [int(round(float(r))) for r in ratings[-3:]]
            parts.append("Recent reads: "
                         + "; ".join(f"{t} ({r}★)" for t, r in zip(rt, rr)) + ".")
        return " ".join(parts)

    for split_file in ("train_user_profiles.json", "valid_v2_user_profiles.json",
                       "test_v2_user_profiles.json"):
        src = OUTP / split_file
        if not src.exists():
            continue
        up = json.loads(src.read_text())
        up3 = {}
        for k, v in up.items():
            card = pattern_card(int(k))
            up3[k] = (card + " " + v) if card else v
        dst = OUTP / split_file.replace(".json", "_v3.json")
        dst.write_text(json.dumps(up3, ensure_ascii=False))
        n_p = sum(1 for v in up3.values() if "Reads series:" in v or "Follows authors:" in v)
        print(f"{dst.name}: {len(up3)} 条，含模式卡 {n_p} ({n_p/len(up3):.1%})", flush=True)
    print(f"done {time.perf_counter() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
