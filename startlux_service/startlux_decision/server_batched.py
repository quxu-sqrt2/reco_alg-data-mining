"""Micro-batching server for StartLux-Decision.

Based on the official `startlux_decision/server.py` (Apache-2.0, see ../NOTICE).
Differences:

- requests are collected for a short window and answered with one `decide_batch`
  pass when more than one request is waiting;
- a single request keeps the model's CUDA-graph fast path;
- `/health` exposes queue depth, batch sizes and latency counters.

    python -m startlux_decision.server_batched --model /data/AI/StartLux-Decision-0.8B --port 18090
"""
import argparse
import json
import os
import queue
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch


class _Job:
    __slots__ = ("state", "questions", "images", "event", "answers", "usage", "error", "t_enqueue", "batch_size")

    def __init__(self, state, questions, images):
        self.state = state
        self.questions = questions
        self.images = images
        self.event = threading.Event()
        self.answers = None
        self.usage = None
        self.error = None
        self.t_enqueue = time.perf_counter()
        self.batch_size = 1


class _Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = 0
        self.batches = 0
        self.batched_requests = 0
        self.total_batch_size = 0
        self.total_latency = 0.0
        self.max_latency = 0.0
        self.started = time.time()

    def record(self, batch_size: int, latency: float) -> None:
        with self.lock:
            self.requests += batch_size
            self.batches += 1
            self.batched_requests += batch_size
            self.total_batch_size += batch_size
            self.total_latency += latency * batch_size
            self.max_latency = max(self.max_latency, latency)

    def snapshot(self, depth: int) -> dict:
        with self.lock:
            avg_batch = self.total_batch_size / self.batches if self.batches else 0.0
            avg_latency = self.total_latency / self.batched_requests if self.batched_requests else 0.0
            return {
                "uptime_s": round(time.time() - self.started, 1),
                "requests": self.requests,
                "batches": self.batches,
                "avg_batch_size": round(avg_batch, 2),
                "avg_latency_ms": round(1000 * avg_latency, 2),
                "max_batch_latency_ms": round(1000 * self.max_latency, 2),
                "queue_depth": depth,
            }


class Batcher:
    """One worker thread owns the model; HTTP threads enqueue and wait."""

    def __init__(self, engine, max_batch: int = 8, min_batch: int = 8, window_ms: float = 1.0, mode: str = "auto"):
        self.engine = engine
        self.max_batch = max(1, int(max_batch))
        self.min_batch = max(2, min(int(min_batch), self.max_batch))
        self.window = max(0.0, float(window_ms) / 1000.0)
        self.mode = mode
        self.queue: queue.Queue[_Job] = queue.Queue()
        self.stats = _Stats()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run, name="startlux-batcher", daemon=True)
        self._worker.start()

    @property
    def depth(self) -> int:
        return self.queue.qsize()

    def submit(self, state, questions, images, timeout: float = 300.0):
        job = _Job(state, questions, images)
        self.queue.put(job)
        if not job.event.wait(timeout):
            raise TimeoutError(f"no answer within {timeout:.0f}s")
        if job.error is not None:
            raise job.error
        return job.answers, job.usage, job.batch_size, (time.perf_counter() - job.t_enqueue) * 1000

    def _collect(self) -> list[_Job]:
        first = self.queue.get()
        jobs = [first]
        deadline = time.perf_counter() + self.window
        while len(jobs) < self.max_batch:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                jobs.append(self.queue.get(timeout=remaining))
            except queue.Empty:
                break
        return jobs

    def _run(self) -> None:
        while not self._stop.is_set():
            jobs = self._collect()
            if self._stop.is_set():
                for job in jobs:
                    job.error = RuntimeError("server shutting down")
                    job.event.set()
                return
            started = time.perf_counter()
            use_batch = self.mode == "batch" or (
                self.mode == "auto" and len(jobs) >= self.min_batch
            )
            try:
                if not use_batch:
                    for job in jobs:
                        try:
                            job.answers, job.usage = self.engine.decide(
                                job.state, job.questions, images=job.images
                            )
                            job.batch_size = 1
                        except BaseException as exc:  # isolate bad requests on the graph path
                            job.error = exc
                else:
                    requests = [
                        (job.state, job.questions, job.images) if job.images else (job.state, job.questions)
                        for job in jobs
                    ]
                    results = self.engine.decide_batch_with_usage(requests)
                    for job, (answers, usage) in zip(jobs, results):
                        job.answers, job.usage = answers, usage
                        job.batch_size = len(jobs)
            except BaseException as exc:  # one bad request must not kill the worker
                for job in jobs:
                    if job.answers is None and job.error is None:
                        job.error = exc
            finally:
                latency = time.perf_counter() - started
                self.stats.record(len(jobs), latency)
                for job in jobs:
                    job.event.set()

    def close(self) -> None:
        self._stop.set()


def _build_handler(engine, batcher, name: str, backend: str, released: str, verbose: bool):
    max_body = 64 << 20

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("x-typesafe-request-id", uuid.uuid4().hex)
            self.end_headers()
            self.wfile.write(data)

        def _error(self, code: int, message: str) -> None:
            self._send(code, {"error": message,
                              "detail": [{"loc": ["body"], "msg": message, "type": "value_error"}]})

        def do_GET(self) -> None:
            path = self.path.rstrip("/")
            if path in ("/health", "/v1/health"):
                body = {
                    "status": "ok",
                    "model": name,
                    "backend": backend,
                    "fast_kernels": engine.fast_kernels,
                    "cuda_graphs": len(engine.graphs),
                    "images": getattr(engine, "vision", None) is not None,
                    "max_length": getattr(engine, "max_length", None),
                    "batch_mode": batcher.mode,
                    "min_batch": batcher.min_batch,
                    "max_batch": batcher.max_batch,
                }
                body.update(batcher.stats.snapshot(batcher.depth))
                return self._send(200, body)
            if path == "/v1/models":
                return self._send(200, {"models": [{
                    "name": name,
                    "description": "StartLux-Decision typed decision model",
                    "release_date": released,
                }]})
            self._error(404, "not found")

        def do_POST(self) -> None:
            if self.path.rstrip("/") not in ("/v1/systemone", "/v1/decide"):
                return self._error(404, "not found")
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0 or length > max_body:
                    raise ValueError(f"body must be 1..{max_body} bytes")
                body = json.loads(self.rfile.read(length))
                questions = body.get("questions")
                if not isinstance(questions, dict) or not questions:
                    raise ValueError("questions must be a non-empty object")
                images = body.get("images") or None
                if images is not None:
                    if not isinstance(images, list) or not all(isinstance(x, str) for x in images):
                        raise ValueError("images must be a list of base64 strings or data URIs")
                    if backend != "torch":
                        raise ValueError("images need the torch backend")
                    from .model import load_image
                    images = [load_image(x, paths=False) for x in images]
            except (ValueError, json.JSONDecodeError) as exc:
                return self._error(400, str(exc))

            started = time.perf_counter()
            try:
                answers, usage, batch_size, queue_ms = batcher.submit(body.get("state"), questions, images)
            except ValueError as exc:
                return self._error(422, str(exc))
            except TimeoutError as exc:
                return self._error(503, str(exc))
            except Exception as exc:
                if verbose:
                    traceback.print_exc()
                return self._error(500, f"{type(exc).__name__}: {exc}")
            self._send(200, {
                "answers": answers,
                "usage": usage,
                "model": name,
                "latency_ms": round(1000 * (time.perf_counter() - started), 2),
                "server_ms": round(queue_ms, 2),
                "batch_size": batch_size,
            })

        def log_message(self, *args) -> None:
            if verbose:
                super().log_message(*args)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/AI/StartLux-Decision-0.8B")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    ap.add_argument("--name", default="StartLux-Decision-0.8B")
    ap.add_argument("--max-length", type=int, default=262144)
    ap.add_argument("--max-pixels", type=int, default=1 << 20)
    ap.add_argument("--no-images", action="store_true", help="text-only: saves memory and load time")
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--min-batch", type=int, default=8,
                    help="auto mode: only merge when this many requests are waiting")
    ap.add_argument("--batch-window-ms", type=float, default=1.0)
    ap.add_argument("--batch-mode", choices=("auto", "graph", "batch"), default="auto",
                    help="auto: CUDA Graph below --min-batch, micro-batch above it")
    ap.add_argument("--no-warm-batch", action="store_true", help="skip the eager-path warm-up")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    from .model import StartLuxDecision

    t0 = time.perf_counter()
    engine = StartLuxDecision(
        a.model,
        device=a.device,
        max_length=a.max_length,
        images=not a.no_images,
        max_pixels=a.max_pixels,
        graphs=not a.no_graphs,
    )
    load_s = time.perf_counter() - t0

    demo_state = {"ticket": "I was charged twice for order #4411 and the app still shows it as unpaid."}
    demo_questions = {
        "team": {"type": "choice", "instructions": "Which team should handle this ticket?",
                 "criteria": {"billing": "Payments, refunds and invoices",
                              "shipping": "Delivery and tracking",
                              "technical": "App, login and account problems"}},
        "urgent": {"type": "noul", "instructions": "Should this ticket be answered today?"},
        "severity": {"type": "score", "instructions": "How severe is the impact?",
                     "criteria": ["cosmetic", "annoying", "blocks the customer"]},
    }
    engine.decide(demo_state, demo_questions)
    graph_note = "off"
    if engine.graphs:
        diff = engine.self_test(demo_state, demo_questions)
        graph_note = f"{len(engine.graphs)} graphs, self-test {diff:.2e}"
        if diff > 0.02:
            print("graph readout disagrees with eager path; graphs disabled", flush=True)
            engine.graphs = {}

    warm_note = "skipped"
    if not a.no_warm_batch:
        warm_n = min(max(2, a.min_batch), a.max_batch)
        t = time.perf_counter()
        engine.decide_batch_with_usage([(demo_state, demo_questions)] * warm_n)
        torch.cuda.synchronize()
        warm_note = f"{warm_n} requests in {1000 * (time.perf_counter() - t):.0f}ms"

    try:
        released = json.load(open(os.path.join(a.model, "decision_config.json"))).get("release_date", "2026-10-01")
    except (OSError, ValueError):
        released = "2026-10-01"

    batcher = Batcher(engine, max_batch=a.max_batch, min_batch=a.min_batch,
                      window_ms=a.batch_window_ms, mode=a.batch_mode)
    handler = _build_handler(engine, batcher, a.name, "torch", released, a.verbose)
    server = ThreadingHTTPServer((a.host, a.port), handler)
    server.daemon_threads = True

    print(f"{a.name} ready in {load_s:.1f}s on http://{a.host}:{a.port}/v1/systemone", flush=True)
    print(f"  fast kernels: {engine.fast_kernels} | cuda graphs: {graph_note} | "
          f"images: {'on' if engine.vision is not None else 'off'} | "
          f"batch: {a.batch_mode}, merge at {a.min_batch}..{a.max_batch}, "
          f"window {a.batch_window_ms}ms | eager warm-up: {warm_note}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        batcher.close()
        server.server_close()


if __name__ == "__main__":
    main()