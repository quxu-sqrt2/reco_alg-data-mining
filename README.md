# 图协同推荐中的负反馈与评论属性研究

AI3602 数据挖掘课程项目，Goodreads 剧透研究子集。研究显式低评分与评论属性对推荐准确性、已知低分命中和目录覆盖的影响。

当前流程包含真正训练的 BPR-MF、两层 LightGCN、带显式低分 pairwise loss 的 LightGCN，以及验证集选择的图模型 / ItemCF / 属性融合。图模型与低分版本各跑三个随机种子。

> 最新入口、缓存核验与历史结果边界见 [当前版本](docs/当前版本.md)。修正版 15/178 全量结果与最终文件清单见 `docs/results/`；旧排序网络成绩仅作历史追溯。

## 当前实验口径

- 原始时间切分：train / valid / test。图模型和属性特征只使用 train；发布的文本 L2 训练负采样读取 valid/test 高分项排除未来正例，不能称为所有方法均完全隔离未来信息。
- 验证集选检查点与融合权重，保存冻结文件后才评价 test。
- 对 23,551 本训练期图书做全库排序，先屏蔽已读；统计每个用户全部测试高分正例，不强行塞入正例。
- 6,000 个测试用户，40,421 个高分正例；报告 NDCG、Recall、已观察低分命中、覆盖率及配对 bootstrap 区间。
- 同时保留去属性消融、显式低分损失对照、三个种子波动和改善 / 变差 / 持平案例。

统一重跑口径 NDCG@10：Graph-hybrid 0.032937 → L2 0.036546（配对 CI 不含零）；GraphEns 0.035755 → L2 0.038008（CI 含零）。完整数据、置信区间与消融见正式报告和 `docs/results/`。

正式数字、公式与限制见 [当前实验报告](docs/05-图推荐与严格评测.md)，本地模型与产物位置见 [README_LOCAL](README_LOCAL.md)。

旧版随机候选的 0.3039 等数字存在验证 / 测试隔离错误，不再作为正式提升结论。历史方案保留在 `docs/02-选题与实验方案.md`，Amazon 实验在 `docs/04-amazon归档.md`。

## 复现

训练需要自备 `data/raw/goodreads/reviews_spoiler_raw.json.gz`；本地已有处理结果时无需重新下载。图书元数据 `books.json.gz` 仅用于生成标题等 Demo 缓存，模型训练不依赖它。

```bash
pip install -r requirements-train.txt
python scripts/prepare_goodreads.py
python scripts/extract_goodreads_text.py
python scripts/prepare_goodreads_features.py
# Linux / 已分配的单卡环境；依次训练七个模型并做验证、测试。
CUDA_VISIBLE_DEVICES=0 bash scripts/run_goodreads_gpu_suite.sh
pytest
```

已准备好 npz 和训练评论时，可以从特征准备开始。仅重新评测已有模型：

```bash
python scripts/run_goodreads_benchmark.py --runs outputs/graph_runs \
  --selection docs/benchmark_v2_selection.json
```

Demo 使用正式评测保存的推荐结果，需要 `book_titles.json` 和 `books.txt` 标题缓存（可通过 `scripts/extract_goodreads_book_text.py` 生成）：

```bash
python scripts/build_goodreads_graph_demo.py
python scripts/build_goodreads_demo_html.py
# 浏览器打开 demo_goodreads/index.html
pip install matplotlib
python scripts/plot_goodreads_benchmark.py
```

## 一代抽样评测：迁移图模型

GCN / Graph-hybrid 可以复用已训练权重，在一代抽样候选上评价。统一入口：

```bash
python scripts/run_goodreads_sampled_benchmark.py --device cpu
```

包含 Popularity、两种 ItemCF、Shared-fusion、已有 MF / LightGCN / 低分版本、
Graph-aspect、Graph-hybrid 及其去属性消融、GraphEns 和低分后验惩罚。
各方法共用候选，打分沿用二代完整目录标准化；仅 valid 选参数，冻结后评价 test。
没有把测试目标传给打分器，也没有使用 test 标签构造训练样本。

默认 GraphEns 使用本地已有的三个 64 维 LightGCN 种子，**不同于 l2lab 的六模型集成**。
六模型权重齐备时，显式指定成员即可；不会静默替换缺失的权重：

```bash
python scripts/run_goodreads_sampled_benchmark.py --device cuda \
  --ensemble-runs lgcn-d256x2 lgcn-d128x3 lgcn-d128x3-s2027 \
  lgcn-d128x3-s2028 lgcn-d128x3-s2029 lgcn-d128x3-s2030
```

输出与复现说明见 [一代图模型迁移实验](docs/06-一代图模型迁移.md)。

## 下载权重与离线 Demo

互动展示从 [首页推荐](demo_goodreads/home.html) 开始：书店式书架（每本书有 AI 插图、
中英双语书名与简介），「▲ 想读 / ▼ 没兴趣」投票，点卡进详情页，满 3 票出推荐；
L2 现场模式使用完整的 15 轮 / 178 对 Batcher 网络，默认取前 5 轮（62 对）并复用 CUDA Graph 优化，只显示轻量轮次进度，完成立即出结果。本机 6 次稳态端到端实测 p50 约 514 ms（不含画像 LLM 与浏览器渲染）。
默认只展示图推荐；主动切换 L2 时才生成画像并执行五轮，结果使用会话缓存。侧边导航直达各分类、页首和推荐区。
模型配置（画像 LLM + 本地决策网关）在页头「模型设置」中持久化，不入库；画像模型名称必须在设置页或本地配置中明确填写。
本地默认文件 `demo_goodreads/local_config.js`（gitignored）可预填。
打开页面、启动网页服务和切换 L2 的操作见 [用法](demo_goodreads/用法.md)。
依赖和合并权重准备好后，可用 `bash scripts/start_demo.sh` 一次启动书店与 L2；StartLux 服务源码已随仓库提供。
封面与双语内容由 `scripts/generate_demo_covers.py` / `scripts/generate_demo_i18n.py`
批量生成，并经子代理逐张 NSFW/课堂适宜性审查（不合规者安全提示词重生成）。
原画像 12 个案例的已保存结果见 [原画像复跑页](demo_goodreads/catalog_profile.html)。

```bash
python scripts/download_goodreads_weights.py
python scripts/run_goodreads_sampled_benchmark.py --device cpu \
  --ensemble-runs lgcn-d256x2 lgcn-d128x3 lgcn-d128x3-s2027 \
  lgcn-d128x3-s2028 lgcn-d128x3-s2029 lgcn-d128x3-s2030 \
  --out outputs/benchmark_v1_graph_six
python scripts/build_goodreads_weights_demo.py
python scripts/build_goodreads_weights_demo.py --protocol 2
```

双击 [一代 Demo](demo_goodreads/weights.html) 或 [二代 Demo](demo_goodreads/catalog.html) 即可离线打开。
两页独立展示各自结果，顶部突出 NDCG 相对提升，并可互相切换；一代默认展示六模型融合的 18.11%。
图权重下载到 `outputs/graph_runs/`，文本 adapter 下载到 `outputs/pairwise_l2/`，均不进 Git。
下载会核验发布方提供的大小和 SHA256。两代页面都可选择“图推荐 + 文本 L2”，
查看基座与 LoRA 真实推理后的离线案例；打开页面无需运行模型。

重新生成 L2 案例（需要 CUDA GPU、本地处理数据与图评测产物）：

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements-l2.txt
python scripts/download_goodreads_l2_base.py
.venv\Scripts\python.exe scripts/build_goodreads_l2_demo.py
```

生成脚本保留页面现有样式。L2 比较仅针对固定展示案例，不与全体测试用户的图模型指标混算。
图模型与文本 L2 的负采样范围区别见 [权重与 Demo 说明](docs/07-下载权重与Demo.md)。

## 目录

- `src/recommender/ranking.py`：全库、多正例评估与统计。
- `scripts/train_goodreads_graph.py`：MF / LightGCN / 显式低分损失训练。
- `scripts/run_goodreads_benchmark.py`：冻结验证选择、测试、消融与分组。
- `outputs/graph_runs/`：模型表示、检查点、配置和训练日志，不进版本库。
- `outputs/benchmark_v2/`：完整结果、逐用户指标和 top-200，不进版本库。
- `docs/`：正式报告、冻结参数、环境信息、图表和 AI 使用记录。
- `demo_goodreads/`：由真实推荐结果生成的离线 Demo，复制时保留同目录 `l2.js`。

数据与模型不进版本库；分支使用 `feat/`、`fix/`，合并前运行 pytest。
