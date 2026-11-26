"""调用兼容 OpenAI 协议的接口做评论方面抽取。

只需要环境变量 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL。结果按评论内容哈希缓存，
重跑不会重复计费。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request

ASPECTS = ("剧情", "演技", "节奏", "画面", "配乐", "结局", "情感")

PROMPT = """你是电影评论分析器。对每条评论，判断它明确评价了哪些方面，以及是褒还是贬。
方面只能取：剧情、演技、节奏、画面、配乐、结局、情感。
褒记 1，贬记 -1，没提到就不要出现在结果里。

只输出一个 JSON 数组，不要任何解释。格式：
[{"i": 1, "a": {"剧情": 1, "演技": -1}}, {"i": 2, "a": {}}]

评论：
{reviews}
"""


def key_of(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class LLMClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, timeout: int = 180):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL", "deepseek-chat")
        self.timeout = timeout
        if not self.base_url or not self.api_key:
            raise RuntimeError("缺少 LLM_BASE_URL 或 LLM_API_KEY")

    def chat(self, prompt: str) -> str:
        # 注意：不少中转代理不支持 response_format=json_object，会对该参数直接 502，
        # 所以靠提示词约束 JSON，再在 parse_array 里兜底解析。
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"]
            except (urllib.error.URLError, KeyError, json.JSONDecodeError) as exc:
                if attempt == 2:
                    raise
                print(f"  调用失败（{exc}），重试", flush=True)
                time.sleep(2 * (attempt + 1))
        return ""


def parse_array(raw: str) -> list[dict]:
    """模型可能把数组包在对象里，两种都兼容。"""
    raw = raw.strip()
    start = raw.find("[")
    end = raw.rfind("]")
    if start >= 0 and end > start:
        try:
            return json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            pass
    try:
        obj = json.loads(raw)
        for value in obj.values():
            if isinstance(value, list):
                return value
    except json.JSONDecodeError:
        pass
    return []


def extract_batch(client: LLMClient, texts: list[str]) -> list[dict[str, int]]:
    """一次请求最多 20 条评论，返回与输入等长的方面字典列表。"""
    numbered = "\n".join(f"{i + 1}. {t[:600]}" for i, t in enumerate(texts))
    raw = client.chat(PROMPT.replace("{reviews}", numbered))
    parsed = parse_array(raw)
    out = [{} for _ in texts]
    for item in parsed:
        try:
            idx = int(item.get("i")) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(texts):
            aspects = item.get("a") or {}
            out[idx] = {k: int(v) for k, v in aspects.items() if k in ASPECTS and v in (1, -1)}
    return out


def load_cache(path: str) -> dict[str, dict[str, int]]:
    cache: dict[str, dict[str, int]] = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                cache[rec["k"]] = rec["a"]
    except FileNotFoundError:
        pass
    return cache


def append_cache(path: str, entries: list[tuple[str, dict[str, int]]]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        for key, aspects in entries:
            fh.write(json.dumps({"k": key, "a": aspects}, ensure_ascii=False) + "\n")
