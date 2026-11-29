# L2 推理引擎：本机部署与在线 Demo

> 把 Goodreads L2（StartLux-Decision-0.8B + stage-3 合并权重）跑在本机（hezpanggou），
> 经 SSH 反向隧道由局域网网关暴露给整个 LAN；demo 网页（`demo_goodreads/catalog.html`）
> 作为纯客户端直连该服务，浏览器内实时跑 Batcher 排序网络，**demo 内部无任何推理引擎**。

## 架构

```
浏览器（LAN 任意机器）
   │  POST /v1/systemone  (Authorization: Bearer sk-mamba-out)
   ▼
局域网网关  http://<网关IP>:18091        ← SSH 反向隧道 + 端口转发（手工运维，不入库）
   │
   ▼
本机 127.0.0.1:18090  scripts/serve_l2_engine.py
   └─ StartLux-Decision-0.8B-goodreads-s3（基座 + stage-3 LoRA 已合并）
```

- 引擎只绑 `127.0.0.1`；局域网暴露完全由隧道层完成，引擎不直接对公网/局域网开放。
- 全部 API（含 `/health`）需要 API key；固定为 `sk-mamba-out`（LAN 演示用途，
  可用 `--api-key` / 环境变量 `L2_API_KEY` 覆盖）。
- 已开启 CORS（`Access-Control-Allow-Origin: *` + OPTIONS 预检），浏览器可跨域直连。

## 部署步骤

### 1. 合并模型（一次性）

```bash
../reco_alg-data-mining/startlux_service/.venv/bin/python \
    scripts/merge_l2_adapter.py \
    --adapter outputs/release/pairwise-l2-adapter/adapter_ep0 \
    --out /data/AI/StartLux-Decision-0.8B-goodreads-s3
```

产出与基座结构完全一致的完整检查点（LoRA 已并入文本塔），并逐元素核对
`W + B@A·(alpha/r)`。若已有合并产物则只做核对。

### 2. 启动引擎

```bash
nohup ../reco_alg-data-mining/startlux_service/.venv/bin/python \
    scripts/serve_l2_engine.py \
    --model /data/AI/StartLux-Decision-0.8B-goodreads-s3 \
    > outputs/_l2_service.log 2>&1 &
```

- 默认 `127.0.0.1:18090`，`--max-batch 32 --min-batch 8 --batch-window-ms 2`。
- 复用 startlux_decision 的 micro-batching（等待窗口内多请求合并成一次批量前向）。
- 监听 backlog 已调到 256（默认 5 会在高并发新连接下 RST）。
- 崩溃自愈：`while true; do <启动命令>; sleep 3; done` 包一层即可。

### 3. 局域网暴露（手工运维，不入库）

引擎只监听本机回环。通过 SSH 反向隧道把 `127.0.0.1:18090` 挂到局域网网关上，
再在网关上做一个用户态端口转发（绑 `0.0.0.0`）即可。隧道与转发器的具体配置属于
运维细节，**不进入本仓库**；仓库中的 demo 配置直接写网关对应的 base url。

### 4. 验证

```bash
# 鉴权：无 key 应 401
curl --noproxy '*' -o /dev/null -w '%{http_code}\n' http://127.0.0.1:18090/health
# 带 key 应 200
curl --noproxy '*' -H 'Authorization: Bearer sk-mamba-out' http://127.0.0.1:18090/health
```

注意本机若有 `http_proxy`（如 clash），访问局域网/回环地址要 `--noproxy '*'`，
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
`GET /health` 返回模型名、微批统计、平均时延。

## 压测

```bash
# 本机（真实画像）
../reco_alg-data-mining/startlux_service/.venv/bin/python \
    scripts/bench_l2_engine.py --concurrency 16 --requests 128 --questions 16
# 任意机器（合成画像，纯 stdlib；地址换成你的网关）
python3 scripts/bench_l2_engine.py --synthetic --url http://<网关IP>:18091 \
    --concurrency 16 --requests 96 --questions 16
```

5070 Ti 实测（16 问/请求）：

| 场景 | 吞吐 | 时延 p50 | 微批 |
| --- | --- | --- | --- |
| 本机 c8×11问（demo 形态） | 123 对/s | 630ms | 1.9 |
| 本机 c32 | 105 对/s | 4.4s | 18.7 |
| 本机 c64（饱和） | 116 对/s | 8.5s | 31.0/32 |
| LAN 客户端 c16（经隧道） | 151 对/s | 1.6s | 12.4 |

单用户在线重排（一轮 ~11 对一次请求）：4 轮 ≈ 0.3–3s，10 轮 ≈ 1–7s（视并发）。

## Demo 接入

`demo_goodreads/catalog.html`（二代 · 全库推荐）右侧算法选择器新增三档
**GraphEns + L2 在线**（精简 3 轮 / 标准 4 轮 / 完整 10 轮）：

- 选中后出现「在线 L2 重排」面板：API 地址与 Key（**base url 不随仓库分发**——
  首次使用在面板填写网关地址，存 localStorage；Key 固定 `sk-mamba-out`）、
  测试连接、运行按钮。
- 运行即按 Batcher 网络（K=30，107 对）逐轮请求引擎并实时重绘列表，
  案例内 NDCG@10（与离线 `ranking_metrics` 同公式）随轮次更新。
- 案例数据（GraphEns top-30 候选、画像、命中标记、API 配置）由
  `scripts/build_demo_l2_live.py` 注入 `catalog.json`；该脚本同时用
  ItemCF-positive top-10 与既有案例逐一对拍，保证注入管线与原始 benchmark 一致。
- 离线打开（无服务）时静态列照常可用，L2 档会提示连接失败，不影响其它功能。

## 故障排查

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 401 | 缺/错 API key | 检查 `Authorization: Bearer sk-mamba-out` |
| 502 | 本机代理拦截 | `--noproxy '*'` / 浏览器代理绕过局域网地址 |
| 高并发 RST | listen backlog | 已在脚本内调到 256，勿用旧版 |
| 服务无响应 | 5070 Ti 偶发 SIGILL | 用 supervisor 循环重启；避免与其它 CUDA 任务并发 |
| demo 一直「连接中」 | 隧道/转发器掉了 | 检查网关 `ss -tln \| grep 18091` 与隧道进程 |
