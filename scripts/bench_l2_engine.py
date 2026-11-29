"""L2 推理引擎压测：真实画像两两决策，多并发批量请求。

    ../reco_alg-data-mining/startlux_service/.venv/bin/python \
        scripts/bench_l2_engine.py --url http://127.0.0.1:18090 \
        --concurrency 16 --requests 128 --questions 16

报告吞吐、p50/p95/p99 时延、服务端微批合并统计（/health 前后差值）。
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INSTRUCTIONS = ("Based on the reader's taste profile, which of these two books would "
                "the reader enjoy more? Choose the one they'd like better.")

# 直连，绕过本机 http_proxy（clash 等代理高并发下会 502）
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(url: str, key: str, payload: dict, timeout: float = 120.0):
    req = urllib.request.Request(url.rstrip("/") + "/v1/systemone",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}"})
    t = time.perf_counter()
    with _OPENER.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read())
    return body, 1000 * (time.perf_counter() - t)


def get_health(url: str, key: str) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/health",
                                 headers={"Authorization": f"Bearer {key}"})
    with _OPENER.open(req, timeout=30) as resp:
        return json.loads(resp.read())


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18090")
    ap.add_argument("--key", default="sk-mamba-out")
    ap.add_argument("--requests", type=int, default=128)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--questions", type=int, default=16, help="每请求的对数（模拟一轮排序）")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--profiles", default="outputs/profiles_pool")
    ap.add_argument("--synthetic", action="store_true",
                    help="无画像数据时用合成文本（纯 stdlib，可在任意机器上跑）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import random
    rng = random.Random(args.seed)
    if args.synthetic:
        words = ("fantasy mystery romance thriller history science magic war love death "
                 "journey kingdom dragon detective space empire court family quest").split()
        def fake_profile():
            return ("Genre: %s. Plot: %s. Themes: %s. Tone: %s." % tuple(
                " ".join(rng.choice(words) for _ in range(rng.randint(4, 10)))
                for _ in range(4)))
        item_prof = {str(i): fake_profile() for i in range(2000)}
        user_prof = {str(i): "Loves: %s. Dislikes: %s. Pattern: %s." % tuple(
            " ".join(rng.choice(words) for _ in range(rng.randint(6, 14)))
            for _ in range(3)) for i in range(200)}
    else:
        pool = Path(args.profiles)
        item_prof = json.loads((pool / "item_profiles.json").read_text())
        user_prof = json.loads((pool / "test_v2_user_profiles.json").read_text())
    items = list(item_prof)
    users = list(user_prof)
    print(f"画像：{len(users)} 用户 / {len(items)} 商品", flush=True)

    def make_payload():
        state = user_prof[rng.choice(users)]
        questions = {}
        for k in range(args.questions):
            a, b = rng.sample(items, 2)
            questions[f"q{k}"] = {"type": "choice", "instructions": INSTRUCTIONS,
                                  "criteria": {"A": item_prof[a], "B": item_prof[b]}}
        return {"state": state, "questions": questions}

    for _ in range(args.warmup):
        post(args.url, args.key, make_payload())
    h0 = get_health(args.url, args.key)

    lat, batches = [], []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(post, args.url, args.key, make_payload())
                for _ in range(args.requests)]
        for f in futs:
            body, ms = f.result()
            lat.append(ms)
            batches.append(body.get("batch_size", 1))
    elapsed = time.perf_counter() - t0
    h1 = get_health(args.url, args.key)

    total_q = args.requests * args.questions
    print(f"{args.requests} 请求 × {args.questions} 问，并发 {args.concurrency}")
    print(f"  吞吐: {args.requests / elapsed:.1f} 请求/s = {total_q / elapsed:.0f} 对/s")
    print(f"  时延 ms: p50 {pct(lat, .5):.0f}  p95 {pct(lat, .95):.0f}  "
          f"p99 {pct(lat, .99):.0f}  max {max(lat):.0f}")
    print(f"  服务端微批: 平均 {statistics.mean(batches):.1f} 最大 {max(batches)}；"
          f"health 计数 Δrequests={h1['requests'] - h0['requests']} "
          f"Δbatches={h1['batches'] - h0['batches']}")


if __name__ == "__main__":
    main()
