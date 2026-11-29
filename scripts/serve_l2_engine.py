"""Goodreads L2 推理引擎启动器（本机部署）。

在 startlux_service 的批处理服务之上加两件东西：
  1. API key 鉴权（固定 `sk-mamba-out`，可用 --api-key / L2_API_KEY 覆盖）
  2. CORS 头 + OPTIONS 预检（demo 网页从浏览器跨域直连）

引擎本体（模型加载 / CUDA graph / micro-batch）完全复用 startlux_decision.server_batched，
本脚本不重新实现推理。startlux_service 不在本仓库内，用 --service-dir 指向其 checkout。

    ../reco_alg-data-mining/startlux_service/.venv/bin/python \
        scripts/serve_l2_engine.py \
        --model /data/AI/StartLux-Decision-0.8B-goodreads-s3

    # 高并发压测（另一终端）
    ../reco_alg-data-mining/startlux_service/.venv/bin/python \
        ../reco_alg-data-mining/startlux_service/bench.py \
        --url http://127.0.0.1:18090 --concurrency 16 --requests 128

请求格式（POST /v1/systemone，头 `Authorization: Bearer sk-mamba-out`）：
    {"state": "<用户画像文本>",
     "questions": {"q0": {"type": "choice",
                          "instructions": "...",
                          "criteria": {"A": "<候选甲画像>", "B": "<候选乙画像>"}}}}
响应：{"answers": {"q0": {"probabilities": {"A": p, "B": 1-p}, ...}}, "batch_size": ...}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

DEFAULT_API_KEY = "sk-mamba-out"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/AI/StartLux-Decision-0.8B-goodreads-s3")
    ap.add_argument("--service-dir", default="../reco_alg-data-mining/startlux_service",
                    help="startlux_service checkout 路径（含 startlux_decision 包）")
    ap.add_argument("--host", default="127.0.0.1",
                    help="默认仅 localhost；局域网暴露走 SSH 隧道，不要直接绑 0.0.0.0")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--api-key", default=os.environ.get("L2_API_KEY", DEFAULT_API_KEY))
    ap.add_argument("--name", default="StartLux-Decision-0.8B-goodreads-s3")
    ap.add_argument("--max-batch", type=int, default=32,
                    help="demo 场景批量大：32 对/批（5070 Ti 16G 充裕）")
    ap.add_argument("--min-batch", type=int, default=8)
    ap.add_argument("--batch-window-ms", type=float, default=2.0)
    ap.add_argument("--batch-mode", choices=("auto", "graph", "batch"), default="auto")
    ap.add_argument("--max-length", type=int, default=262144)
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    service_dir = Path(a.service_dir).resolve()
    if not (service_dir / "startlux_decision" / "server_batched.py").exists():
        raise SystemExit(f"startlux_service 未找到：{service_dir}（用 --service-dir 指定）")
    sys.path.insert(0, str(service_dir))

    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    from startlux_decision.model import StartLuxDecision
    from startlux_decision import server_batched as sb

    t0 = time.perf_counter()
    engine = StartLuxDecision(a.model, device=None, max_length=a.max_length,
                              images=False, graphs=not a.no_graphs)
    print(f"模型加载 {time.perf_counter() - t0:.1f}s fast_kernels={engine.fast_kernels}",
          flush=True)

    # 预热 + CUDA graph 自检（与 server_batched.main 相同）
    demo_state = {"ticket": "warm up"}
    demo_q = {"team": {"type": "choice", "instructions": "pick",
                       "criteria": {"A": "x", "B": "y"}}}
    engine.decide(demo_state, demo_q)
    if engine.graphs:
        diff = engine.self_test(demo_state, demo_q)
        if diff > 0.02:
            print("graph 自检不符，禁用 CUDA graphs", flush=True)
            engine.graphs = {}
    engine.decide_batch_with_usage([(demo_state, demo_q)] * max(2, a.min_batch))
    torch.cuda.synchronize()

    try:
        released = json.load(open(os.path.join(a.model, "decision_config.json"))).get(
            "release_date", "2026-10-01")
    except (OSError, ValueError):
        released = "2026-10-01"

    batcher = sb.Batcher(engine, max_batch=a.max_batch, min_batch=a.min_batch,
                         window_ms=a.batch_window_ms, mode=a.batch_mode)
    base_handler = sb._build_handler(engine, batcher, a.name, "torch", released, a.verbose)
    api_key = a.api_key

    class AuthedHandler(base_handler):
        """加 API key 鉴权与 CORS；推理路径完全走父类。"""

        def _cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers",
                             "Authorization, Content-Type, X-API-Key")

        def _send(self, code, obj) -> None:  # noqa: ANN001 - 与父类签名一致
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self._cors()
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self) -> None:  # 浏览器预检
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _authorized(self) -> bool:
            if not api_key:
                return True
            if self.headers.get("Authorization", "") == f"Bearer {api_key}":
                return True
            return self.headers.get("X-API-Key", "") == api_key

        def do_GET(self) -> None:
            if not self._authorized():
                return self._error(401, "missing or wrong API key")
            super().do_GET()

        def do_POST(self) -> None:
            if not self._authorized():
                return self._error(401, "missing or wrong API key")
            super().do_POST()

    from http.server import ThreadingHTTPServer

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 256  # 默认 backlog=5，高并发新连接会被 RST（须在 listen 前生效）

    server = Server((a.host, a.port), AuthedHandler)
    print(f"{a.name} ready on http://{a.host}:{a.port}/v1/systemone "
          f"(api key {'on' if api_key else 'OFF'}, cors on)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        batcher.close()
        server.server_close()


if __name__ == "__main__":
    main()
