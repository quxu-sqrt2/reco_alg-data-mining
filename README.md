# 融合正负反馈与评论偏好提取的电影推荐

AI3602 数据挖掘 2026 秋期末小组项目。

研究两种评分之外的信号在推荐里的作用：用户明确不喜欢的影片（负反馈），以及评论文本中提取的细粒度偏好属性。把两者融合进同一个排序函数，与热门、ItemCF、矩阵分解基线对比，分析准确性与避雷率的权衡，并给出可交互 Demo。

## 当前状态

数据流水线、评估协议、热门与 ItemCF 基线已跑通，16 个单测通过。第一版数字：ItemCF NDCG@10 0.3470、Recall@10 0.5104，比热门的 0.3158 / 0.4904 略好，但踩雷率也更高（3.23% vs 2.98%）。下一步是 BPR-MF 基线，然后是正负画像与评论属性融合。

## 目录

```
docs/            课程要求整理、选题与实验方案、AI 使用记录
src/recommender/ data（数据读取）、eval（候选集与评估）、metrics、baselines
scripts/         prepare_data.py（CSV→npz）、run_baselines.py
tests/           单测
data/            原始与中间数据（不进版本库）
outputs/         实验结果、图表、模型产物（不进版本库）
```

## 快速开始

```bash
pip install -r requirements.txt
python scripts/prepare_data.py                 # 需要先放好 data/raw/amazon23/*.csv
python scripts/run_baselines.py --users 20000  # 结果写到 outputs/baseline_results.md
pytest
```

原始数据下载（约 413 MB）：

```bash
base=https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/benchmark/5core/last_out
for s in train valid test; do curl -sL "$base/Movies_and_TV.$s.csv" -o "data/raw/amazon23/Movies_and_TV.$s.csv"; done
```

## 文档

- [课程项目要求](docs/01-课程项目要求.md)：日期、评分、提交清单
- [选题与实验方案](docs/02-选题与实验方案.md)：数据取舍、方法、实验矩阵、分工、时间线
- [AI 使用记录](docs/ai-log/README.md)：写 AI 使用说明报告的素材

## 时间线

11/26 基线出数，11/29 主要实验与 Demo 完成，11/30 海报与排练，12/1 课堂展示，12/6 Canvas 提交。

## 协作约定

分支用 `feat/`、`fix/` 前缀，合并前保证 `pytest` 通过。数据和各人跑出的中间结果不进库，只提交能复现的脚本。
