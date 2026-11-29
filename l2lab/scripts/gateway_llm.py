"""网关 LLM 客户端（localhost:3001/v1, model=auto）：并发 chat completion + 磁盘缓存。

调用量不限，用线程池并发。所有生成结果按 key 缓存到 outputs/llm_cache/，避免重复调用。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:3001/v1")
API_KEY = os.environ.get("LLM_API_KEY",
                         "freellmapi-b94bc18f28dea32dd3fbd7b754baef602fd7c0fe08ce0b39")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "auto")
CACHE_DIR = Path("outputs/llm_cache")


class RateLimiter:
    """令牌桶限速：限制请求启动速率（RPM）。"""

    def __init__(self, rpm):
        self.interval = 60.0 / rpm
        self.lock = threading.Lock()
        self.next_ok = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            if now < self.next_ok:
                time.sleep(self.next_ok - now)
                now = time.monotonic()
            self.next_ok = max(now, self.next_ok) + self.interval


_LIMITER = RateLimiter(rpm=float(os.environ.get("GATEWAY_RPM", "150")))


def _cache_path(key: str) -> Path:
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{h}.json"


def chat(messages, model=None, max_tokens=300, temperature=0.3,
         cache_key=None, retries=8, timeout=180, thinking=None) -> str:
    model = model or DEFAULT_MODEL
    """单次 chat completion，带缓存与重试。返回文本。thinking=False 关闭推理。"""
    if cache_key:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cp = _cache_path(cache_key)
        if cp.exists():
            return json.loads(cp.read_text())["content"]
    body = {"model": model, "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature}
    if thinking is False and os.environ.get("LLM_THINKING_PARAM", "1") == "1":
        body["thinking"] = {"type": "disabled"}
    if os.environ.get("LLM_VLLM_NOTHINK") == "1":
        # vLLM + Qwen3：默认 thinking-on，用 chat template 关闭
        body["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(retries):
        _LIMITER.wait()
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.post(f"{BASE_URL}/chat/completions",
                                json=body, headers=headers)
            if r.status_code == 200:
                content = r.json()["choices"][0]["message"]["content"].strip()
                if cache_key:
                    cp.write_text(json.dumps({"content": content}, ensure_ascii=False))
                return content
            last_err = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code == 429:
                # 限流：按 reset 提示退避（默认 ~15s）
                wait = 15.0
                try:
                    import re
                    m = re.search(r"reset ~(\d+)s", r.text)
                    if m:
                        wait = float(m.group(1)) + 3.0
                except Exception:
                    pass
                time.sleep(wait)
                continue
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chat failed after {retries}: {last_err}")


def chat_batch(requests, workers=32, thinking=None, **kw):
    """并发批量。requests: [(cache_key, messages), ...] -> {cache_key: content}。

    失败的项记为 None（调用方决定重试或跳过）；前 3 个失败打印错误。"""
    out = {}
    err_shown = [0]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(chat, msgs, cache_key=ck, thinking=thinking, **kw): ck
                for ck, msgs in requests}
        done = 0
        for fut in as_completed(futs):
            ck = futs[fut]
            try:
                out[ck] = fut.result()
            except Exception as e:
                out[ck] = None
                if err_shown[0] < 3:
                    print(f"  [chat失败] {ck}: {e}", flush=True)
                    err_shown[0] += 1
            done += 1
            if done % 200 == 0:
                print(f"  llm batch {done}/{len(requests)}", flush=True)
    return out
