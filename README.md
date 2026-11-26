# 融合正负反馈与评论偏好提取的电影推荐

AI3602 数据挖掘 2026 秋期末小组项目。

研究两种评分之外的信号在推荐里的作用：用户明确不喜欢的影片（负反馈），以及评论文本中提取的细粒度偏好属性。把两者融合进同一个排序函数，与热门、ItemCF、矩阵分解基线对比，分析准确性与避雷率的权衡，并给出可交互 Demo。

## 当前状态

结论已修订（11/26）。初版看到的"正负画像降踩雷率两个数量级"，经组内评审指出后重测：候选集里放了训练期的负反馈商品，而这些商品同时用于构建画像，指标接近同义反复。按标准做法剔除历史后，正负画像比只看正反馈的 ItemCF **更差**（0.3760 vs 0.3818，t=−12.0）；把 1–5 星一律当正反馈反而最好（0.4053，相对 itemcf +0.0235，t=+15.2）。

第三套 held-out 负例协议（负例不参与画像）显示：负反馈把没见过的讨厌商品进前十的比例从 44.3% 压到 40.6%，代价是 NDCG 掉 1.7 个点。

项目定位因此改为"用三种评估协议量化一个容易被高估的效应"。一条命令复现三套数字：

```bash
python scripts/run_protocol_comparison.py --users 20000
```

评论偏好这条链路也做了：从用户自己的评论里抽"剧情/演技/节奏/画面/配乐/结局/情感"七个方面，算"他在意什么 × 电影口碑如何"。词典版在 12,424 个用户上没有可测收益（+0.12 点，t=1.19），而且必须先剔除用户自己写的那条评论，否则是泄漏。LLM 版管道已实现（`src/recommender/llm.py`），需要 API key 才能真跑：

```bash
LLM_BASE_URL=... LLM_API_KEY=... python scripts/run_review_experiment.py --backend llm
```

## 目录

```
docs/            课程要求整理、选题与实验方案、AI 使用记录
src/recommender/ data（数据读取）、eval（候选集与评估）、metrics、baselines、models
scripts/         prepare_data / sample_reviews / build_item_text / run_baselines / run_experiments
tests/           单测
data/            原始与中间数据（不进版本库）
outputs/         实验结果、图表、模型缓存（不进版本库）
```

## Demo

`demo/index.html`，单文件，双击打开。八个真实用户案例，左栏是只看喜欢（ItemCF），右栏是减去讨厌（正负画像），左栏里被他打过 1–2 星的条目会标红。

重新生成：

```bash
python scripts/build_demo.py --users 8 --scan 15000
python scripts/build_demo_html.py
```

## 快速开始

```bash
pip install -r requirements.txt
python scripts/prepare_data.py                 # CSV → npz
python scripts/run_experiments.py --users 20000 --tune-users 6000
pytest
```

第一次跑实验要 8 分钟左右（SVD 与 TF-IDF 拟合），之后模型和逐用户结果都有缓存，改超参重跑在 1 分钟内。结果写到 `outputs/experiments.md` 和 `.json`。

原始数据下载（约 1.7 GB）：

```bash
base=https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main
for s in train valid test; do curl -sL "$base/benchmark/5core/last_out/Movies_and_TV.$s.csv" -o "data/raw/amazon23/Movies_and_TV.$s.csv"; done
curl -sL -C - "$base/raw/meta_categories/meta_Movies_and_TV.jsonl" -o data/raw/amazon23/meta_Movies_and_TV.jsonl
python scripts/sample_reviews.py --ranges 10 --mb 80
python scripts/build_item_text.py
```

## 文档

- [课程项目要求](docs/01-课程项目要求.md)：日期、评分、提交清单
- [选题与实验方案](docs/02-选题与实验方案.md)：数据取舍、方法、实验矩阵、分工、时间线
- [AI 使用记录](docs/ai-log/README.md)：写 AI 使用说明报告的素材

## 时间线

11/26 基线出数，11/29 主要实验与 Demo 完成，11/30 海报与排练，12/1 课堂展示，12/6 Canvas 提交。

## 协作约定

分支用 `feat/`、`fix/` 前缀，合并前保证 `pytest` 通过。数据和各人跑出的中间结果不进库，只提交能复现的脚本。
