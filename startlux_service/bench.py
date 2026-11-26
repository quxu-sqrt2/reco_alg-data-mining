"""Latency and throughput benchmark for the StartLux-Decision server.

    uv run python bench.py --concurrency 4 --requests 64
"""
import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from smoke import PAYLOADS


def post(url: str, payload: dict, timeout: float = 120.0) -> tuple[dict, float]:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/systemone", data=data,
                                 headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read())
    return body, 1000 * (time.perf_counter() - started)


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18090")
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--payload", choices=tuple(PAYLOADS), default="support-ticket")
    ap.add_argument("--warmup", type=int, default=8)
    args = ap.parse_args()
    payload = PAYLOADS[args.payload]

    for _ in range(args.warmup):
        post(args.url, payload)

    latencies, batches = [], []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(post, args.url, payload) for _ in range(args.requests)]
        for future in futures:
            body, wall = future.result()
            latencies.append(wall)
            batches.append(body.get("batch_size", 1))
    elapsed = time.perf_counter() - started

    print(f"{args.requests} requests, concurrency {args.concurrency}, payload {args.payload}")
    print(f"  throughput: {args.requests / elapsed:.1f} req/s")
    print(f"  latency wall ms: p50 {pct(latencies, .50):.1f}  p95 {pct(latencies, .95):.1f}  "
          f"p99 {pct(latencies, .99):.1f}  max {max(latencies):.1f}")
    print(f"  server batch size: mean {statistics.mean(batches):.2f}  max {max(batches)}")


if __name__ == "__main__":
    main()