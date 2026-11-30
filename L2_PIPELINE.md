# L2 文本重排管线（正式方法）

> 修正版 15 轮 / 178 对全量重评已完成（同一固定 6000 人、seed=0、7 个连续用户分片）。旧 10 轮 / 107 对分数仅用于追溯。

> 在 L1（GraphEns 图集成 / Graph-hybrid）之上，用 0.8B 决策模型做两两选择重排。
> Graph-hybrid + stage-3：NDCG@10 **0.032937 → 0.036546**，配对 Δ=+0.003609，95% CI [+0.000918, +0.006307]，显著。
> GraphEns + stage-3：NDCG@10 **0.035755 → 0.038008**，配对 Δ=+0.002253，95% CI [-0.000428, +0.004953]，点估计提升但显著性不足。
> 原始结果：`docs/results/benchmark_v2_l2_15r178_hybrid.json` 与 `docs/results/benchmark_v2_l2_15r178_ensemble.json`。

## 架构

```
离线阶段：
  1. LLM 生成商品画像（genre/plot/themes/tone，从标题+描述+评论）
  2. LLM 生成用户画像（loves/dislikes/pattern，从评分历史+书评摘录）
  3. L1 图模型训练（LightGCN，300ep，多种子集成 → GraphEns）
  4. 构造训练对（eval-mimicking：L1 top-30 内部，正例 vs 非正例，排除未来正例）
  5. 两阶段 LoRA 微调（stage-1 随机负例 → stage-3 清洗硬负例）

在线阶段：
  6. L1 图模型打分取 top-30 → L2 排序网络重排（完整 Batcher 网络，178 对/用户，15 轮）

服务化（本机部署 + 局域网 demo）：
  7. merge_l2_adapter.py 合并 LoRA → serve_l2_engine.py 起鉴权推理服务
     → demo_goodreads/catalog.html 在线选档实时重排（详见 docs/L2_SERVICE.md）
```

## 复现步骤

### 0. 前置
```bash
pip install -r requirements.txt
pip install torch transformers peft accelerate scipy  # GPU 训练环境
# 基座模型：StartLux-Decision-0.8B（需单独获取）
```

### 1. 数据准备
```bash
python scripts/prepare_goodreads.py          # 下载+切分（需原始 gz）
python scripts/extract_goodreads_text.py     # 训练期评论文本
python scripts/extract_goodreads_book_text.py # 书名+简介
python scripts/prepare_goodreads_features.py  # 属性特征
```

### 2. 画像生成（LLM，~2h）
```bash
# 需要 LLM 端点（vLLM / 网关），环境变量 LLM_BASE_URL / LLM_MODEL
python scripts/build_profiles_v2.py --stage items --catalog-all
python scripts/build_profiles_v2.py --stage users --split valid_v2 --v2-cap 0
python scripts/build_profiles_v2.py --stage users --split test_v2
```

### 3. L1 图模型训练（~5min/个，串行）
```bash
for seed in 2026 2027 2028 2029 2030; do
  python scripts/train_goodreads_graph.py \
    --out outputs/graph_runs/lgcn-d128x3-s$seed \
    --dim 128 --layers 3 --epochs 300 --patience 8 --seed $seed
done
python scripts/train_goodreads_graph.py \
  --out outputs/graph_runs/lgcn-d256x2 \
  --dim 256 --layers 2 --epochs 300 --patience 8 --seed 2026
```

### 4. 训练对构造（eval-mimicking，~5min）
```bash
python scripts/build_pairwise_evalmimic.py --device cuda
# 输出：outputs/pairwise_evalmimic_train.jsonl + _val.jsonl
```

### 5. 两阶段 LoRA 训练（~5h on 2×A100）
```bash
# stage-1：随机负例（2 epoch）
python scripts/jev_train.py \
  --data outputs/pairwise_train_goodreads.jsonl \
  --val-data outputs/pairwise_val_goodreads.jsonl \
  --out outputs/pairwise_s1 --epochs 2 --batch 192 --grad-ckpt

# stage-3：清洗硬负例微调（2 epoch，从 stage-1 初始化）
python scripts/jev_train.py \
  --data outputs/pairwise_evalmimic_train.jsonl \
  --val-data outputs/pairwise_evalmimic_val.jsonl \
  --init-adapter outputs/pairwise_s1/adapter \
  --out outputs/pairwise_s3 --epochs 2 --batch 96 --grad-ckpt --max-len 2048
```

### 6. 评测（完整 15/178，支持多 A100 用户分片）
```bash
# L1 = Graph-hybrid + L2 = stage-3
python scripts/build_goodreads_l2_v2.py \
  --users 6000 --topk 30 --seed 0 --l1-mode hybrid \
  --l2-method pairs --l2-sort network --pairs-chunk 384 \
  --adapter outputs/pairwise_s3/adapter_ep0 \
  --out outputs/gr_l2v2_profile_6000_k30_hybrid_s3_15r178.json

# L1 = GraphEns + L2 = stage-3（与上一项并行时使用另一张 GPU）
python scripts/build_goodreads_l2_v2.py \
  --users 6000 --topk 30 --seed 0 --l1-mode ensemble \
  --l2-method pairs --l2-sort network --pairs-chunk 384 \
  --adapter outputs/pairwise_s3/adapter_ep0 \
  --out outputs/gr_l2v2_profile_6000_k30_ensemble_s3_15r178.json
```

本次全量结果使用 `--save-shard-data` 和连续分片 `0/1400 + 1400/1200 + 2600/1000 + 3600/800 + 4400/600 + 5000/500 + 5500/500`（offset/users）。A/B 摆放由 `SeedSequence([seed, user_id])` 派生，不随分片改变。全部 15 轮完成后分别聚合：

```bash
PYTHONPATH=src:scripts python scripts/aggregate_l2_shards.py --mode hybrid \
  --out outputs/gr_l2v2_profile_6000_k30_hybrid_s3_15r178.json <7 个 hybrid 分片 JSON>
PYTHONPATH=src:scripts python scripts/aggregate_l2_shards.py --mode ensemble \
  --out outputs/gr_l2v2_profile_6000_k30_ensemble_s3_15r178.json <7 个 ensemble 分片 JSON>
```

聚合器校验 6000 人连续无重复，按用户重算逐轮指标和 paired bootstrap，并用逐轮 Top10 并集重算覆盖率；不是分片平均值的近似拼接。

### 7. 附加实验
```bash
# 低分惩罚 + 协议一
python scripts/run_lowhit_and_protocol1.py --device cuda

# 协议一文本 L2 融合
python scripts/run_protocol1_textl2.py --adapter outputs/pairwise_s3/adapter_ep0

# 图集成评测（不含文本 L2）
python scripts/run_graph_ensemble_eval.py --device cuda
```

## 关键设计决策

1. **训练对构造 = 评测协议**：负例从 L1 top-30 采（非随机），排除用户全部未来正例
   （valid∪test）。这是从「不显著」到「显著」的关键——标签污染（8% 未来正例被当负例）
   是此前所有中性结果的根因。
2. **两阶段课程**：先随机负例学粗粒度判别（target vs 无关书），再清洗硬负例学细粒度
   （target vs L1 高分书）。单阶段直接硬负例会因标签污染失效。
3. **排序网络**：Batcher 奇偶归并网络，K=30 为 15 轮 178 对（修正版；旧实现缺
   归并 base case 比较，仅 107 对且位置 0 永不参与——PR #4 审查发现，0-1 原则验证）。
   跨用户批量化；完整 15 轮单用户 A100 时延约 3s，现场 demo 前 5 轮在本机 CUDA Graph 服务实测约 514ms。
4. **画像用原始 LLM 生成**（genre/plot/themes/tone + loves/dislikes/pattern）——
   v3 元数据注入（系列/作者）对 NDCG 无额外增益（s4 ≈ s3），非必要组件。

## 文件清单

| 文件 | 用途 |
| --- | --- |
| `scripts/build_profiles_v2.py` | LLM 画像生成（商品+用户） |
| `scripts/profiles_common.py` | 采样口径定义（嵌套、LOO、排除集） |
| `scripts/build_pairwise_evalmimic.py` | 清洗训练对构造 |
| `scripts/build_goodreads_l2_v2.py` | 协议 v2 评测（排序网络 + L1/L2 融合） |
| `scripts/train_goodreads_graph.py` | LightGCN 训练（含难负例 BPR 选项） |
| `scripts/run_graph_ensemble_eval.py` | 图集成评测 |
| `scripts/run_lowhit_and_protocol1.py` | 低分惩罚 + 协议一 |
| `scripts/run_protocol1_textl2.py` | 协议一文本 L2 融合 |
| `scripts/gateway_llm.py` | LLM 客户端（vLLM/网关） |
| `scripts/jev_train.py` | LoRA 训练器（ reco-recall/scripts/） |
| `scripts/jev_pairwise.py` | 两两决策推理（ reco-recall/scripts/） |
| `scripts/merge_l2_adapter.py` | LoRA 合并为可部署检查点（含逐元素核对） |
| `scripts/serve_l2_engine.py` | 本机推理服务（API key + CORS + micro-batch） |
| `scripts/bench_l2_engine.py` | 引擎压测（真实/合成画像，高并发） |
| `scripts/build_demo_l2_live.py` | demo 在线 L2 数据注入（含 ItemCF 对拍） |

实验性代码（v3 增强、探针、旧构造器等）在 `l2lab/scripts/`。
