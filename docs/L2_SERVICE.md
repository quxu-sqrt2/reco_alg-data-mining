# L2 推理引擎：本机部署与在线 Demo

> 把 Goodreads L2（StartLux-Decision-0.8B + stage-3 合并权重）跑在本机，
> demo 网页（`demo_goodreads/catalog.html`）作为纯客户端直连本机服务，
> 浏览器内实时跑 Batcher 排序网络，**demo 内部无任何推理引擎**。

## 架构

```
浏览器（本机）
   │  POST http://127.0.0.1:18090/v1/systemone
   │  Authorization: Bearer sk-mamba-out
   ▼
scripts/serve_l2_engine.py（127.0.0.1:18090）
   └─ StartLux-Decision-0.8B-goodreads-s3（基座 + stage-3 LoRA 已合并）
```

- 引擎只绑 `127.0.0.1`，仅本机可达；要对局域网开放请自行加反向代理/隧道
  （属运维操作，不入库）。
- 全部 API（含 `/health`）需要 API key；固定为 `sk-mamba-out`（演示用途，
  可用 `--api-key` / 环境变量 `L2_API_KEY` 覆盖）。
- 已开启 CORS（`Access-Control-Allow-Origin: *` + OPTIONS 预检），浏览器可跨域直连。

## 一键启动

StartLux 源码、启动器、封面和页面均在本仓库。准备好依赖及合并权重后，从项目根目录运行：

```bash
bash scripts/start_demo.sh
```

首次环境安装运行 `bash startlux_service/setup_kernels.sh`；模型准备见下节。启动器只监听回环地址，默认不启用鉴权；如需 key，通过 `L2_API_KEY` 环境变量设置并在页面中填写相同值。具体账号和 `demo_goodreads/local_config.js` 不入库。

## 从零跑通 demo 的 L2（fresh clone）

```bash
git clone <repo> && cd reco-goodreads

# 1. 引擎环境：startlux_service 的 venv（含 torch/transformers/peft/fla）
#    基座模型 StartLux-Decision-0.8B 需单独获取；
#    stage-3 LoRA 从 ModelScope 下载（DAN666/goodreads-pairwise-l2）

# 2. 合并权重（一次性，CPU 即可）
startlux_service/.venv/bin/python \
    scripts/merge_l2_adapter.py \
    --adapter <下载的 adapter_ep0 路径> \
    --out /data/AI/StartLux-Decision-0.8B-goodreads-s3

# 3. 启动引擎（画像 LLM 默认直连网关；/llm 代理仍可选用）
nohup startlux_service/.venv/bin/python \
    scripts/serve_l2_engine.py \
    --model /data/AI/StartLux-Decision-0.8B-goodreads-s3 \
    > outputs/_l2_service.log 2>&1 &

# 4. 打开 demo（任选其一）
cd demo_goodreads && python3 -m http.server 8901   # 然后访问 http://127.0.0.1:8901/catalog.html
# 或直接用浏览器打开 catalog.html
```

右侧算法选「GraphEns + L2 在线 · 标准 5 轮」→ 点「▶ 运行」。API 地址默认自动填
`http://<当前主机名>:18090`（本机打开即 127.0.0.1:18090），Key 已预填，均可在面板修改
（存 localStorage）。

**数据说明**：demo 运行所需的 12 案例 × 30 候选 + 画像 + 用户画像已全部嵌入
`demo_goodreads/catalog.json`（随仓库分发），无需额外数据。全量画像池
（`outputs/profiles_pool/`，23.5k 商品 / 6k 用户）不入 git——仅重建 demo 数据
（`build_demo_l2_live.py`）或跑全量评测时才需要，需重跑画像管线生成。

## 引擎细节

- 默认 `127.0.0.1:18090`，`--max-batch 32 --min-batch 8 --batch-window-ms 0`（单用户不空等；多请求压测可显式设置等待窗口）。
- 按修正版 15 轮 / 178 对调度预录真实多问题 Graph：问题数去重为 `8/9/10/11/12/13/14/15`，长度档覆盖到 1024，共 72 个 shape。
- 启动时执行真实长度候选的 Graph/eager 概率自检与逐 shape 预热；失败会明确回退 eager。首页现场模式只取前 5 轮（`15/14/14/10/9`，62 对）。
- 画像默认直连 `https://az.gptplus5.com/v1`，模型为 `deepseek-v4-flash`；保留完整提示词与 120 词要求，并显式发送 `thinking: {type: disabled}`。密钥只放在 ignored 的 `local_config.js` 或浏览器设置中。网关已验证 CORS；如需改用其它上游，仍可通过 `/llm/*` 代理与 `LLM_UPSTREAM` 覆盖。
- 监听 backlog 256（默认 5 会在高并发新连接下 RST）。
- 崩溃自愈：`while true; do <启动命令>; sleep 3; done` 包一层即可
  （5070 Ti 多 CUDA 任务并发时偶发 SIGILL，独占显卡稳定）。

## 验证

```bash
# 鉴权：无 key 应 401
curl --noproxy '*' -o /dev/null -w '%{http_code}\n' http://127.0.0.1:18090/health
# 带 key 应 200
curl --noproxy '*' -H 'Authorization: Bearer sk-mamba-out' http://127.0.0.1:18090/health
```

注意本机若有 `http_proxy`（如 clash），访问回环/局域网地址要 `--noproxy '*'`，
否则高并发下代理会 502。

## API

`POST {base}/v1/systemone`，头 `Authorization: Bearer sk-mamba-out`：

```json
{"state": "<用户画像文本>",
 "questions": {"q0": {"type": "choice",
                      "instructions": "Based on the reader's taste profile, ...",
                      "criteria": {"A": "<候选甲画像>", "B": "<候选乙画像>"}}}}
```

响应：`{"answers": {"q0": {"probabilities": {"A": p, "B": 1-p}}}, "batch_size": ...}`。
`GET /health` 返回模型名、微批统计、平均时延；`GET /v1/models` 模型列表。

## 压测

```bash
startlux_service/.venv/bin/python \
    scripts/bench_l2_engine.py --concurrency 16 --requests 128 --questions 16
# 无画像数据的机器上用合成画像（纯 stdlib）
python3 scripts/bench_l2_engine.py --synthetic --url http://127.0.0.1:18090 \
    --concurrency 16 --requests 96 --questions 16
```

5070 Ti 实测（16 问/请求）：

| 场景 | 吞吐 | 时延 p50 | 微批 |
| --- | --- | --- | --- |
| 本机 c8×11问（demo 形态） | 123 对/s | 630ms | 1.9 |
| 本机 c32 | 105 对/s | 4.4s | 18.7 |
| 本机 c64（饱和） | 116 对/s | 8.5s | 31.0/32 |

单用户在线重排按轮次串行、轮内多对一次请求；首页五轮是低时延档位，完整 15 轮可选但不作为现场默认。

2026-11-30 修正版 72-shape 本机实测：直接通过前端 `l2engine.js` 串行执行 `15/14/14/10/9` 五轮，
预热 2 次后测量 6 次，总时延 513.0–514.1 ms，p50 = **513.9 ms**；五轮 p50 分别约
124 / 116 / 116 / 81 / 77 ms。该口径包含五轮 HTTP 与真实 0.8B 推理，不含画像 LLM 和浏览器渲染。
健康检查确认 `fast_kernels=true`、`cuda_graphs=72`；旧 54-shape、四轮 34 对时延不再作为当前协议结果。

## Demo 接入

`demo_goodreads/catalog.html`（二代 · 全库推荐）右侧算法选择器有 GraphEns 列与三档
**GraphEns + L2 在线**（精简 3 轮 / 标准 5 轮 / 完整 15 轮）：

- 选中后出现「在线 L2 重排」面板：API 地址（默认本机，可改）与 Key、测试连接、
  运行按钮。
- 运行即按修正版 Batcher 网络（K=30，完整 15 轮 / 178 对）逐轮请求引擎并实时重绘列表，
  案例内 NDCG@10（与离线 `ranking_metrics` 同公式）随轮次更新。
- 案例数据（GraphEns top-30 候选、画像、命中标记）由
  `scripts/build_demo_l2_live.py` 注入 `catalog.json`；该脚本同时用
  ItemCF-positive top-10 与既有案例逐一对拍，保证注入管线与原始 benchmark 一致。
- 引擎不在线时静态列照常可用，L2 档会提示连接失败，不影响其它功能。

## 故障排查

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 401 | 缺/错 API key | 检查 `Authorization: Bearer sk-mamba-out` |
| 502 | 本机代理拦截 | `--noproxy '*'` / 浏览器代理绕过回环地址 |
| 高并发 RST | listen backlog | 已在脚本内调到 256，勿用旧版 |
| 服务无响应 | 5070 Ti 偶发 SIGILL | 用 supervisor 循环重启；避免与其它 CUDA 任务并发 |
| demo 一直「连接中」 | 引擎没起 | `curl 127.0.0.1:18090/health` 确认 |
