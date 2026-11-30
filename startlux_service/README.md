# StartLux-Decision-0.8B 本地推理服务

`StartLux-Decision-0.8B` 是一个按选项输出概率的决策模型：选择题、是/否题、量表题都在一次前向里完成，不生成文本。本目录是它的本地部署与加速封装。

- 模型权重：`/data/AI/StartLux-Decision-0.8B`（1.75 GB safetensors，Qwen3.5 混合线性注意力，256K 上下文，带视觉塔）
- 官方推理包：`startlux_decision/`，Apache-2.0，来源见 `NOTICE`
- 本目录改动：新增跨请求微批处理服务 `server_batched.py`，以及批量调用带 usage 的 `decide_batch_with_usage()`

vLLM 没有为这个架构提供后端（模型卡片里的 `vllm` 为空），官方推荐使用自带推理包，本目录沿用该路径。

## 环境

- Python 3.13（官方预编译 kernel 只有 cp313）
- PyTorch 2.10.0（PyPI 轮子内置 CUDA 12.8，支持 RTX 5070 Ti / sm_120）
- transformers 5.8.1
- flash-linear-attention 0.5.2
- causal-conv1d 1.7.0（cu12 / torch2.10 / cp313 预编译轮子）

```bash
cd startlux_service
./setup_kernels.sh    # 下载 causal-conv1d 轮子 + uv sync + 检查 fast kernels
```

`causal-conv1d` 的预编译轮子不在 PyPI，GitHub 直连可能超时，脚本默认走 `ghfast.top` 镜像；可用 `GITHUB_MIRROR` 覆盖。轮子放在 `vendor/`，被 `.gitignore` 排除。

> 注意：不要在该环境下直接执行 `uv sync` 之前删掉 `vendor/` 里的轮子。`pyproject.toml` 通过 `[tool.uv.sources]` 引用它，缺失时 `uv sync` 会报错；这正是为了避免手动安装的包在下次同步时被静默删除。

确认 fast kernels 生效：

```bash
uv run python -m startlux_decision.check /data/AI/StartLux-Decision-0.8B
# fast kernels: active
```

如果显示 `NOT active`，linear-attention 会退回纯 PyTorch 路径，慢十倍以上；不要在这种状态下上线。临时允许慢路径可以设 `STARTLUX_ALLOW_SLOW=1`，仅用于调试。

## 启动

```bash
./serve.sh
# 等价于
# .venv/bin/python -m startlux_decision.server_batched \
#   --model /data/AI/StartLux-Decision-0.8B --host 127.0.0.1 --port 18090 \
#   --no-images --batch-mode auto --min-batch 8 --max-batch 8 --batch-window-ms 1
```

启动时会：

1. 以 bf16 加载模型，编译/预热 fast kernels；
2. 录制 1–4 行、128–4096 token 的 CUDA Graph；
3. 跑一次 demo 请求做 warm-up，并用 eager 路径自检 Graph 读数（误差 > 0.02 自动关闭 Graph）。

`--no-images` 跳过视觉塔，省 0.2–0.9 GB 显存与加载时间；决策请求只用文本。

## 请求

`POST /v1/systemone`，返回每题的概率与选择。三种题型：

```bash
curl -s localhost:18090/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "state": {"user": {"liked": ["The Matrix", "Inception", "Arrival"],
                       "disliked": ["Battlefield Earth", "Cats"]},
              "candidate": {"title": "Dune: Part Two", "genres": ["sci-fi", "drama"]}},
    "questions": {
      "recommend": {"type": "noul", "instructions": "Should this movie be recommended?"},
      "genre_fit": {"type": "choice", "instructions": "Which aspect fits best?",
                    "criteria": {"taste": "Matches liked sci-fi films",
                                 "novelty": "Something new",
                                 "popularity": "Popular right now"}},
      "priority": {"type": "score", "instructions": "How high should it rank?",
                   "criteria": ["skip", "low", "medium", "high"]}
    }
  }'
```

响应：

```json
{
  "answers": {
    "recommend": {"type": "noul", "noul": 0.93},
    "genre_fit": {"type": "choice", "choice": "taste", "confidence": 0.71,
                  "probabilities": {"taste": 0.71, "novelty": 0.18, "popularity": 0.11}},
    "priority": {"type": "score", "score": 2.8, "confidence": 0.64, "...": "..."}
  },
  "usage": {"input_tokens": 412, "output_tokens": 0},
  "model": "StartLux-Decision-0.8B",
  "latency_ms": 8.4,
  "server_ms": 1.1,
  "batch_size": 1
}
```

`latency_ms` 是 HTTP 层总耗时，`server_ms` 是排队 + 推理，`batch_size` 是本次请求所在微批的大小。

其他端点：

- `GET /health`：fast kernels、CUDA Graph 数量、队列深度、平均 batch、平均延迟
- `GET /v1/models`
- `POST /v1/decide`：`/v1/systemone` 的别名

Python 直连（不经过 HTTP）：

```python
from startlux_decision import StartLuxDecision

m = StartLuxDecision("/data/AI/StartLux-Decision-0.8B", images=False)
answers, usage = m.decide(state, questions)
batch = m.decide_batch_with_usage([(state, questions), (state2, questions2)])
```

## 做了哪些加速

官方实现本身已经是针对这个模型的最优路径，本目录在此基础上做服务层优化：

| 优化 | 作用 |
| --- | --- |
| flash-linear-attention + causal-conv1d | 线性注意力与短卷积走融合 kernel，缺失时慢 10 倍以上 |
| bf16 权重与前向 | 1.75 GB 权重，16 GB 显卡余量充足 |
| CUDA Graph | 1–4 题、常见长度整段 replay，去掉逐层 kernel launch |
| 一次前向回答一个请求的所有题 | 题与题只在最后一位读 logits，互不影响 |
| 长前缀共享 | 同一请求的题共享证据，超过 4096 token 时证据只 prefill 一次 |
| 跨请求微批 | 多请求同时到达时合并成一次 `decide_batch`，提高吞吐 |
| 单请求走 Graph | `auto` 模式下 batch=1 时仍走 CUDA Graph，保证低延迟 |
| TF32 / 单 worker | 关闭无关精度开销；单 worker 避免 GPU 并发争抢 |
| 跳过视觉塔 | 文本决策不需要视觉编码器 |

`--batch-mode auto`（默认）在只有一个请求排队时走 Graph，多个请求时走微批；`graph` 强制逐请求低延迟，`batch` 强制全部走微批以提高吞吐。

## 测试

```bash
# 四类决策请求：工单路由、电影推荐、内容审核、是/否
uv run python smoke.py --url http://127.0.0.1:18090

# 并发压测
uv run python bench.py --url http://127.0.0.1:18090 --requests 64 --concurrency 4

# 决策质量自检：11 个有明显方向的题
uv run python sanity.py --url http://127.0.0.1:18090
```

## 实测

RTX 5070 Ti 16 GB，单卡，bf16，`--no-images`，40 个 CUDA Graph，`--max-batch 8`：

| 场景 | p50 延迟 | 吞吐 | 说明 |
| --- | --- | --- | --- |
| 冷启动 | — | — | 加载 + 录制 Graph 约 49 s；二次启动约 13 s |
| 单请求 3 题（工单示例） | 14.4 ms | 68 req/s | 走 CUDA Graph，server 侧 12–15 ms |
| 并发 4，64 请求 | 51.7 ms | 75.7 req/s | 4 个请求串行走 Graph（4×12 ms） |
| 并发 16，64 请求 | 158 ms | 96.3 req/s | 平均 batch 7.1，合批后吞吐约 +40% |
| 首轮 eager 合批 | — | — | 启动时预热 8 请求耗时 76 ms，避免首个真实批次触发 Triton 编译 |

单请求延迟与官方 H200 数字（3 题 12.2 ms）同量级；吞吐受单 worker 与单卡限制。延迟敏感用 `--batch-mode graph`，吞吐优先可把 `--max-batch` 调到 16。

## 许可

- 模型权重：CC BY-NC 4.0，仅限非商业研究与个人使用，需署名 StartLux Labs。
- `startlux_decision/` 推理代码：Apache-2.0，见 `LICENSE` 与 `NOTICE`。
- 本目录新增的服务代码同样按 Apache-2.0 使用。