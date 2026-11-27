# 融合负反馈与评论属性的图书推荐

AI3602 数据挖掘 2026 秋期末小组项目。

在协同推荐的基础上，研究"用户不喜欢什么"和"用户在意什么"能否提供额外价值。数据用 Goodreads 剧透研究子集（1.24M 条有效评分、18.9k 用户、25.5k 本书），方法为共享协同表示打底、负反馈与评论属性参与重排：

```text
S(u,i) = normalize(B) − α·normalize(D) + β·A
```

B 是全部训练交互的 ItemCF 分数，D 是候选与用户低分书籍的平均相似度，A 是用户属性关注度与图书属性口碑的匹配。

## 当前状态

Goodreads 数据、时间切分、基线与融合实验已跑通，参数在验证集上选、在测试集上报告。

- 评论属性：NDCG@10 +0.56 个点（配对 t=4.17）
- 负反馈：NDCG 基本不变，踩雷率 2.76% → 2.63%
- 两者叠加：**0.3039 / 踩雷 2.40%**，同时超过最好的基线（ItemCF 仅高评分 0.3021 / 2.51%）

补充：候选 Recall@200 只有 24.5%，重排增益受召回上限约束；LLM 属性在同一批评论上没有优于词典；短历史用户用负反馈会掉点，低分历史 ≥3 条的用户收益最大。

完整数字与协议见 `docs/02-选题与实验方案.md`。Amazon 版实验已归档到 `docs/04-amazon归档.md`。

## 目录

```
docs/                    要求整理、方案与结果、AI 使用记录、Amazon 归档
src/recommender/         goodreads（数据与评估集）、aspects（属性词表）、
                         baselines、models、metrics、llm（LLM 抽取客户端）
scripts/                 prepare_goodreads、extract_goodreads_text、
                         run_goodreads_main、run_goodreads_fusion
data/processed_goodreads/ 切分后的 npz、编号表、训练期评论文本（不进版本库）
demo/                    Amazon 版对比页面（旧）
demo_goodreads/          图书版对比页面（当前版本）
```

## 快速开始

```bash
pip install -r requirements.txt

# 1. 下载并切分（需要 data/raw/goodreads/reviews_spoiler_raw.json.gz）
python scripts/prepare_goodreads.py
# 2. 抽出训练期评论文本（属性抽取用）
python scripts/extract_goodreads_text.py
# 3. 基线与负反馈惩罚
python scripts/run_goodreads_main.py --users 6000
# 4. 属性与融合，验证集选参、测试集报告
python scripts/run_goodreads_fusion.py --valid-users 3000 --test-users 6000

# 5. 生成 Demo（需要书名）
python scripts/build_goodreads_demo.py --users 8 --scan 4000
python scripts/build_goodreads_demo_html.py
# 打开 demo_goodreads/index.html

pytest
```

数据下载：

```bash
curl -sL -C - "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_reviews_spoiler_raw.json.gz" \
  -o data/raw/goodreads/reviews_spoiler_raw.json.gz
```

## 协作约定

分支用 `feat/`、`fix/` 前缀，合并前保证 `pytest` 通过。数据、中间结果和模型缓存不进库，只提交能复现的脚本。
