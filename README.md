# 正负反馈分离的电影推荐

在 Amazon Reviews 2023 · Movies_and_TV 上回答一个问题：**用户明确打过低分的影片，应该怎样进入推荐模型？** 我们把"喜欢"和"讨厌"拆成两个画像，用正画像减负画像做 item-item 排序，并与热门、ItemCF、矩阵分解和内容模型做统一对比。

> Personalized Movie Recommendation via Fused Positive and Negative Feedback with Review-Based Preference Extraction

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![uv](https://img.shields.io/badge/managed%20by-uv-261230)](https://docs.astral.sh/uv/)
[![tests](https://img.shields.io/badge/tests-20%20passed-brightgreen)](tests)

## 核心结论

- **把 1–2 星从正反馈里分离出来，准确性不降、踩雷率降两个数量级。** 主方法 pn-profile 的 NDCG@10 为 **0.3759**，高于 ItemCF 的 0.3688；neg-rate@10 从 3.64% 降到 **0.03%**。
- **把低分直接混进正反馈是反例。** ItemCF-all 的 NDCG 掉到 0.3477，neg-rate 翻到 8.02%。
- **内容信号在这份数据上没有证据支持。** 元数据 TF-IDF 与评论增强 TF-IDF 单独都弱于 ItemCF，融合后仍低于纯正负画像，作为负结果保留。
- **负反馈的收益依赖候选集。** 在全量排序协议下，候选集里没有注入用户讨厌的商品，pn-profile 与 ItemCF 的数字完全相同；因此不能脱离召回池构造去宣称"降低了踩雷率"。
- **不宣称 SOTA。** 修正"排除已交互商品"后，全量排序池内 NDCG@10 为 0.0369，与公开的 SASRec / BERT4Rec 数字处于同一量级；类别、5-core 口径与划分不同，不作优劣结论。项目目标是回答"负反馈该怎么用"，不是刷榜。

## 主结果

20,000 名测试用户（seed 0），候选集 = 99 个随机未交互商品 + 该用户全部 1–2 星商品 + 测试项；所有方法统一使用"候选集内 min-max + 热门先验"打破并列。

| 方法 | NDCG@10 | Recall@10 | neg-rate@10 | 有负反馈用户 neg-rate@10 | 覆盖率 |
| --- | --- | --- | --- | --- | --- |
| popularity | 0.3158 | 0.4904 | 2.98% | 8.05% | 16.4% |
| itemcf | 0.3688 | 0.5622 | 3.64% | 9.83% | 82.0% |
| itemcf-all（低分当正反馈） | 0.3477 | 0.5685 | 8.02% | 21.64% | 84.4% |
| svd-mf（32 维） | 0.0380 | 0.0907 | 0.05% | 0.14% | 17.0% |
| **pn-profile（α=0.5）** | **0.3759** | 0.5612 | **0.03%** | **0.08%** | 82.4% |
| content（元数据 TF-IDF） | 0.2958 | 0.4471 | 1.21% | 3.26% | 62.6% |
| content+评论 TF-IDF | 0.2694 | 0.4505 | 0.06% | 0.18% | 66.5% |
| fusion（β=0.25） | 0.3698 | 0.5437 | 0.02% | 0.04% | 85.2% |

配对检验（同一批用户）：pn 相对 itemcf，NDCG 提升 +0.0071（t=12.6），neg-rate 下降 3.61 个百分点（t=−59.1）；融合相对 pn 反而低 0.0061（t=−5.2）。完整分桶、全量排序与 SOTA 技巧对照见 [docs/results.md](docs/results.md)。

## 方法

用户对商品的正负信号分开建模。喜欢集合取训练集 4–5 星，讨厌集合取 1–2 星，3 星不进入任一画像。cos 为 item-item 余弦相似度，α 在独立调参集上选择：

```text
score(u, x) = Σ_{i ∈ 喜欢(u)} cos(i, x) − α · Σ_{j ∈ 讨厌(u)} cos(j, x)
```

α=0 时退化为只用正反馈的 ItemCF；α>0 时，与用户讨厌过的商品相似的候选会被扣分。实现上使用稀疏矩阵的列归一化与行求和，单用户打分复杂度与历史长度和候选数成正比，不需要训练。

两个工程细节决定结果是否可信：

1. **负反馈商品必须放回候选集。** 标准留一法排除了所有已交互商品，neg-rate 恒为 0，无法度量踩雷。
2. **并列必须显式处理。** ItemCF 会给大量未交互商品相同的 0 分，稳定排序会按候选列表顺序（近似随机）打破并列。统一在候选集内把分数 min-max 到 [0,1]，再加 1e-3 量级的热门先验；不加这条规则时 ItemCF 的 NDCG 被低估 2.2 个点（0.3470 → 0.3688）。

模型定义与对照方法见 [docs/method.md](docs/method.md)。

## 评估协议

- **候选池**：训练集评分数 ≥ 20 的商品，共 61,327 个，覆盖 78.5% 的测试用户。
- **候选集**：99 个随机未交互商品 + 该用户在训练集打过 1–2 星的全部商品 + 测试项。负反馈商品不受候选池限制，顺序固定为 随机负例 → 负反馈商品 → 测试项。
- **指标**：NDCG@10（二值相关性）、Recall@10、neg-rate@10（前 10 位中负反馈商品占比）、覆盖率；全量排序协议另报 HR@10。
- **数据划分**：报告集 20,000 用户（seed 0），调参集 6,000 用户（seed 7）；α、β 只在调参集上选，避免在报告集上调参。
- **两套排序协议**：主表是 100 候选的采样协议；另跑"每个测试项与池内全部 61,327 个商品比较"的全量协议，以及"与全库 197,943 个商品比较"的严格协议。三者不可直接比较。

协议细节、指标公式和已知陷阱见 [docs/evaluation.md](docs/evaluation.md)。

## 快速开始

需要 [uv](https://docs.astral.sh/uv/) 与 Python ≥ 3.10（`uv` 会自动准备解释器）。

```bash
git clone <repo-url> reco-pn-profile
cd reco-pn-profile
uv sync
```

### 1. 准备数据

```bash
# 5-core + leave-one-out 划分，约 413 MB
./scripts/download_data.sh

# CSV → npz（约 20 秒）
uv run python scripts/prepare_data.py

# 单测
uv run pytest
```

数据会写到 `data/processed/`，体积约 574 MB，不进版本库。

### 2. 跑评估

```bash
# 热门与 ItemCF 基线（2,000 用户约 10 秒）
uv run python scripts/run_baselines.py --users 2000

# 主实验：E1–E6，报告集 20,000 + 调参集 6,000
uv run python scripts/run_experiments.py --users 20000 --tune-users 6000

# 全量排序协议：每个测试项与 61,327 个候选比较
uv run python scripts/run_full_ranking.py --users 2000

# 全量排序下的 IDF / 时间衰减 / 热门混合对照
uv run python scripts/try_sota_tricks.py --users 2000
```

结果写到 `outputs/`，包括 Markdown 表与 JSON。逐用户指标会缓存在 `outputs/cache/`，改超参重跑通常 1 分钟内完成；修改打分逻辑后请删掉对应缓存。

内容与融合实验（E3/E4/E6）需要商品文本：

```bash
./scripts/download_data.sh --with-text        # 追加 1.2 GB 元数据
uv run python scripts/sample_reviews.py       # 按字节区间抽样评论
uv run python scripts/build_item_text.py      # 生成 item_text_{meta,reviews}.txt
uv run python scripts/run_experiments.py --users 20000 --tune-users 6000
```

缺少文本文件时，主实验脚本会打印提示并跳过 E3/E4，仍然产出基线与正负画像结果。

### 3. 打开 Demo

```bash
uv run python scripts/build_demo.py --users 8 --scan 15000
uv run python scripts/build_demo_html.py
```

`demo/index.html` 是单文件静态页面，双击即可打开。左栏只看喜欢（ItemCF），右栏减去讨厌（pn-profile α=0.5），用户打过 1–2 星的条目会标红。仓库内已包含生成好的示例。

## 实验清单

| ID | 实验 | 入口 | 产物 |
| --- | --- | --- | --- |
| E1 | 基线：热门、ItemCF、低分混用、SVD-MF | `run_experiments.py` | `outputs/experiments.md` |
| E2 | 负反馈强度 α ∈ {0, 0.5, 1, 2, 3} | `run_experiments.py` | 同上，含 α 曲线 |
| E3 | 内容信号：元数据 vs 评论增强 TF-IDF | `run_experiments.py` | 同上 |
| E4 | 正负画像 × 内容融合系数 β | `run_experiments.py` | 同上 |
| E5 | 按历史长度分桶 | `run_experiments.py` | 同上 |
| E6 | 评论增强对照（同文本加/不加评论） | `run_experiments.py` | 同上 |
| E7 | 全量排序协议（池内 61k / 全库 198k） | `run_full_ranking.py` | `outputs/full_ranking.md` |
| E8 | IDF、时间衰减、热门混合 | `try_sota_tricks.py` | `outputs/sota_tricks.md` |

## 仓库结构

```text
├── src/recommender/
│   ├── data.py          # CSV → npz，统一编号与加载
│   ├── eval.py          # 候选集构造、逐用户评估、汇总
│   ├── metrics.py       # NDCG / Recall / neg-rate / coverage
│   ├── baselines.py     # 热门、ItemCF
│   ├── models.py        # 正负画像、SVD-MF、内容模型、融合、并列规则
│   └── split.py         # 留一法切分工具（主实验使用官方划分）
├── scripts/             # 数据准备、实验、Demo、SOTA 对照
├── tests/               # 指标、候选集、模型、切分的单元测试
├── docs/                # 方法、评估、结果、复现、课程要求、AI 使用记录
├── demo/                # 单文件静态 Demo
├── data/                # 原始与中间数据（不进版本库）
└── outputs/             # 实验结果与缓存（不进版本库）
```

## 数据

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) 的 `Movies_and_TV` 类别，使用官方 `benchmark/5core/last_out` 划分：

| 项目 | 数值 |
| --- | --- |
| 用户 / 商品 | 657,203 / 197,943 |
| 训练集评分 | 6,126,723 |
| 验证 / 测试 | 各 657,203 |
| 评分 ≤ 2 星占比 | 10.9% |
| 商品评分中位数 | 11 |
| 人均训练交互 | 9.3 |

商品元数据约 1.2 GB；完整评论文件 8.4 GB，脚本按字节区间抽样，默认保留约 10% 的区间样本。原始数据与处理产物均被 `.gitignore` 排除，按上面的命令可重建。

## 复现与耗时

单机 CPU 即可，无需 GPU。首次跑主实验约 6–8 分钟（主要是 SVD 与 α 扫描），有缓存后改超参在 1 分钟内；全量排序 2,000 用户约 2.5 分钟；SOTA 技巧对照约 4.5 分钟。逐步命令、预期产物和排错见 [docs/reproduction.md](docs/reproduction.md)。

## 已知限制

- 主表是 20,000 用户的抽样结果，不是全量 657,203 用户；扩大样本会改变小数点后几位，不改变结论方向。
- neg-rate 已压到 0.03%，指标接近饱和；继续优化这个数字意义有限。
- 内容信号只有 TF-IDF 表示，不能据此断言"评论对推荐无用"；只能说明在该表示与稀疏度下无效。
- 负反馈结论依赖候选集构造。全量排序下 α 对 95% 用户的 top-10 没有影响。
- 与 SASRec / BERT4Rec / 生成式推荐不同量级，答辩与文档中均不声称 SOTA。

## 文档

- [方法与对照模型](docs/method.md)：正负画像、ItemCF、SVD-MF、内容模型、融合与并列规则
- [评估协议](docs/evaluation.md)：候选集、指标、两套排序协议、调参划分、已知陷阱
- [完整结果](docs/results.md)：主表、配对检验、分桶、全量排序、SOTA 技巧、负结果与解释
- [复现指南](docs/reproduction.md)：uv 环境、数据下载、每条实验命令、耗时与排错
- [课程项目要求](docs/course-requirements.md)：日期、评分与提交清单（内部资料）
- [AI 使用记录](docs/ai-log/README.md)：提示词、工具调用与验证过程（课程提交材料）

## 协作约定

分支使用 `feat/`、`fix/` 前缀；合并前保证 `uv run pytest` 通过。数据和中间结果不进库，只提交能复现的脚本与文档。