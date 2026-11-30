"""Goodreads L2 推理引擎启动器（本机部署）。

在 startlux_service 的批处理服务之上加两件东西：
  1. API key 鉴权（固定 `sk-mamba-out`，可用 --api-key / L2_API_KEY 覆盖）
  2. CORS 头 + OPTIONS 预检（demo 网页从浏览器跨域直连）

引擎本体（模型加载 / CUDA graph / micro-batch）完全复用 startlux_decision.server_batched，
本脚本不重新实现推理。startlux_service 随本仓库提供，也可用 --service-dir 指向其它 checkout。

    startlux_service/.venv/bin/python \
        scripts/serve_l2_engine.py \
        --model /data/AI/StartLux-Decision-0.8B-goodreads-s3

    # 高并发压测（另一终端）
    startlux_service/.venv/bin/python \
        startlux_service/bench.py \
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
import math
import os
import sys
import time
from pathlib import Path

DEFAULT_API_KEY = "sk-mamba-out"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SERVICE_DIR = PROJECT_ROOT / "startlux_service"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/AI/StartLux-Decision-0.8B-goodreads-s3")
    ap.add_argument("--service-dir", default=str(DEFAULT_SERVICE_DIR),
                    help="仓库内 startlux_service 路径（含 startlux_decision 包）")
    ap.add_argument("--host", default="127.0.0.1",
                    help="默认仅 localhost；局域网暴露走 SSH 隧道，不要直接绑 0.0.0.0")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--api-key", default=os.environ.get("L2_API_KEY", DEFAULT_API_KEY))
    ap.add_argument("--name", default="StartLux-Decision-0.8B-goodreads-s3")
    ap.add_argument("--max-batch", type=int, default=32,
                    help="demo 场景批量大：32 对/批（5070 Ti 16G 充裕）")
    ap.add_argument("--min-batch", type=int, default=8)
    ap.add_argument("--batch-window-ms", type=float, default=0.0,
                    help="单用户请求默认不等待；多请求压测可显式设置等待窗口")
    ap.add_argument("--batch-mode", choices=("auto", "graph", "batch"), default="auto")
    ap.add_argument("--max-length", type=int, default=262144)
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    service_dir = Path(a.service_dir).resolve()
    if not (service_dir / "startlux_decision" / "server_batched.py").exists():
        raise SystemExit(f"startlux_service 未找到：{service_dir}（用 --service-dir 指定）")
    sys.path.insert(0, str(service_dir))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    from startlux_decision.model import GRAPH_LENGTHS, StartLuxDecision, padded_length
    from startlux_decision import jevfmt as J
    from startlux_decision import server_batched as sb
    from goodreads_l2_inference import evaluation_rounds

    rounds = evaluation_rounds(30)
    round_counts = [len(pairs) for pairs in rounds]
    graph_rows = tuple(sorted(set(round_counts)))
    multi_row_max_length = 1024
    print(f"Goodreads Top30：{len(rounds)} 轮，各轮问题数 {round_counts}；"
          f"Graph rows={list(graph_rows)}", flush=True)

    cuda = torch.cuda.is_available()

    def begin_timing() -> float:
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        return time.perf_counter()

    def elapsed_ms(start: float) -> float:
        if cuda:
            torch.cuda.synchronize()
        return 1000 * (time.perf_counter() - start)

    def cuda_peak() -> str:
        return f"{torch.cuda.max_memory_allocated() / (1 << 30):.2f} GiB" if cuda else "n/a"

    demo_state = ("Loves: character-driven science fiction, literary fantasy, thoughtful mysteries and hopeful "
                  "stories about families, friendship and second chances. Enjoys immersive worlds, restrained prose "
                  "and emotional journeys. Dislikes: gratuitous violence, repetitive plots and purely cynical endings. "
                  "Pattern: often prefers reflective novels with a strong sense of place.")
    candidate_a = ("Genre: literary science fiction. Plot: A cartographer returns to a coastal city where memories "
                   "are archived in public maps, and follows a missing friend's trail through changing streets. "
                   "Themes: memory, belonging, grief and the courage to begin again. Tone: lyrical, intimate and "
                   "quietly hopeful, with a layered mystery and a strong sense of place. The story balances an "
                   "imaginative premise with careful character development and a satisfying emotional conclusion. ")
    candidate_b = ("Genre: historical mystery. Plot: Two estranged sisters inherit a bookshop and discover letters "
                   "that reveal an unexplained disappearance in their family's past. Themes: reconciliation, trust, "
                   "community and the stories passed between generations. Tone: warm, observant and suspenseful, "
                   "with intertwined timelines, nuanced relationships and a hopeful resolution. Rich descriptions "
                   "of the shop and its town frame a steadily unfolding puzzle driven by its characters. ")
    candidate_a = (candidate_a * 2)[:600]
    candidate_b = (candidate_b * 2)[:600]

    def make_questions(n: int) -> dict:
        return {f"q{k}": {"type": "choice",
                          "instructions": "Based on the reader's taste profile, which of these two books would "
                                          "the reader enjoy more? Choose the one they'd like better.",
                          "criteria": {"A": candidate_a if k % 2 == 0 else candidate_b,
                                       "B": candidate_b if k % 2 == 0 else candidate_a}}
                for k in range(n)}

    def shape_note(questions: dict, graph: bool) -> str:
        enc = []
        for i, q in enumerate(questions.values()):
            row = J.from_systemone(demo_state, q)
            order = [o["id"] for o in row["options"]]
            enc.append((i, engine._render(row, order), len(order)))
        longest = max(len(t) for _, t, _ in enc)
        n = engine._graph_length(enc) if graph else padded_length(longest)
        if graph and n is None:
            raise RuntimeError(f"真实预热请求未命中 Graph：rows={len(enc)}, longest={longest}")
        return f"shape=({len(enc)},{n}) longest={longest}"

    t0 = time.perf_counter()
    engine = StartLuxDecision(a.model, device=None, max_length=a.max_length,
                              images=False, graphs=not a.no_graphs,
                              graph_rows=graph_rows, graph_lengths=GRAPH_LENGTHS,
                              multi_row_max_length=multi_row_max_length)
    if cuda:
        torch.cuda.synchronize()
    print(f"模型加载 + Graph 预录 {time.perf_counter() - t0:.1f}s "
          f"fast_kernels={engine.fast_kernels} graphs={len(engine.graphs)} "
          f"CUDA 峰值显存={cuda_peak()}", flush=True)
    if engine.graphs:
        print("预录 Graph shapes: " + ", ".join(f"({b},{n})" for b, n in sorted(engine.graphs)), flush=True)

    # 用真实轮次行数和接近前端 600 字符上限的候选文本校验并预热，而非单问题短文本。
    demo_questions = make_questions(max(graph_rows))
    if engine.graphs:
        try:
            note = shape_note(demo_questions, graph=True)
            t0 = begin_timing()
            diff = engine.self_test(demo_state, demo_questions)
            ms = elapsed_ms(t0)
            if not math.isfinite(diff) or diff > 0.02:
                raise RuntimeError(f"graph/eager 最大概率差 {diff}")
            print(f"graph/eager 自检通过 {note} diff={diff:.3e} 耗时={ms:.1f}ms "
                  f"CUDA 峰值显存={cuda_peak()}", flush=True)
            for rows in graph_rows:
                questions = make_questions(rows)
                note = shape_note(questions, graph=True)
                t0 = begin_timing()
                engine.decide(demo_state, questions)
                ms = elapsed_ms(t0)
                print(f"Graph 预热 {note} 耗时={ms:.1f}ms CUDA 峰值显存={cuda_peak()}", flush=True)
        except Exception as e:
            engine.graphs = {}
            print(f"Graph 自检/预热失败（{type(e).__name__}: {e}）；已清空并禁用全部 CUDA Graph，"
                  "后续使用 eager", flush=True)

    if not engine.graphs:
        note = shape_note(demo_questions, graph=False)
        t0 = begin_timing()
        engine.decide(demo_state, demo_questions)
        ms = elapsed_ms(t0)
        print(f"eager 多问题预热 {note} 耗时={ms:.1f}ms CUDA 峰值显存={cuda_peak()}", flush=True)

    warm_n = max(2, a.min_batch)
    warm_questions = make_questions(min(graph_rows))
    note = shape_note(warm_questions, graph=False)
    t0 = begin_timing()
    engine.decide_batch_with_usage([(demo_state, warm_questions)] * warm_n)
    ms = elapsed_ms(t0)
    print(f"eager micro-batch 预热 requests={warm_n}，每请求 {note} 耗时={ms:.1f}ms "
          f"CUDA 峰值显存={cuda_peak()}", flush=True)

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
            if self.path.startswith("/llm/"):
                return self._proxy_llm()
            if not self._authorized():
                return self._error(401, "missing or wrong API key")
            super().do_GET()

        def do_POST(self) -> None:
            if self.path.startswith("/llm/"):
                return self._proxy_llm()
            if not self._authorized():
                return self._error(401, "missing or wrong API key")
            super().do_POST()

        def _proxy_llm(self) -> None:
            """/llm/* → 上游 LLM 网关（默认 Freellmapi，localhost:3001），附 CORS。

            网关本身不带 CORS 头，浏览器跨域 fetch 会 Failed to fetch；
            经本机代理后，demo 的 LLM 调用与决策引擎同域。客户端的
            Authorization（LLM key）原样转发给上游。"""
            import urllib.error
            import urllib.request
            upstream = os.environ.get("LLM_UPSTREAM", "http://localhost:3001")
            url = upstream.rstrip("/") + self.path[len("/llm"):]
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            req = urllib.request.Request(url, data=body, method=self.command)
            for h in ("Authorization", "Content-Type", "X-API-Key"):
                v = self.headers.get(h)
                if v:
                    req.add_header(h, v)
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=300) as resp:
                    data, code = resp.read(), resp.status
                    ctype = resp.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                data, code = e.read(), e.code
                ctype = e.headers.get("Content-Type", "application/json") if e.headers else "application/json"
            except Exception as e:  # 上游掉线/超时
                return self._send(502, {"error": f"llm upstream: {e}"})
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self._cors()
            self.end_headers()
            self.wfile.write(data)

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
