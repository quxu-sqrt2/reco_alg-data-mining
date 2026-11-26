# 复现指南

## 环境

- [uv](https://docs.astral.sh/uv/)（依赖与解释器管理，锁定在 `uv.lock`）
- Python ≥ 3.10，项目默认 3.13（`.python-version`）
- 单机 CPU 即可，不需要 GPU
- 磁盘：原始数据约 1.6 GB（不含评论全量），处理产物约 600 MB，元数据与文本另需约 2 GB

安装 uv 后，在仓库根目录执行：

```bash
uv sync
uv run pytest
```

`uv sync` 会创建 `.venv/`、安装 numpy / scipy / scikit-learn 与本项目（editable），并安装 dev 依赖 pytest。当前测试为 20 个，全部通过。

依赖只有三个运行时库：`numpy`、`scipy`、`scikit-learn`。`pandas` 与 `tqdm` 并未使用，已从旧版 `requirements.txt` 移除。

## 数据获取

### 1. 官方 5-core 划分

```bash
./scripts/download_data.sh
```

下载三个 CSV 到 `data/raw/amazon23/`，约 413 MB：

- `Movies_and_TV.train.csv`
- `Movies_and_TV.valid.csv`
- `Movies_and_TV.test.csv`

来源：`McAuley-Lab/Amazon-Reviews-2023` 的 `benchmark/5core/last_out/`。注意仓库名带连字符，写成 `McAuleyLab` 会返回 401。

### 2. 转成 npz

```bash
uv run python scripts/prepare_data.py
```

读取三份 CSV，统一用户与商品编号，写出：

- `data/processed/amazon23_movies.npz`（约 574 MB）
- `data/processed/users.txt`
- `data/processed/items.txt`

耗时约 20–30 秒。三个划分的编号表一致，后续按用户拼接评论时可直接使用。

### 3. 商品文本（只有内容实验需要）

```bash
./scripts/download_data.sh --with-text        # 元数据，约 1.2 GB
uv run python scripts/sample_reviews.py       # 评论按字节区间抽样
uv run python scripts/build_item_text.py      # 拼成两份 tsv
```

输出：

- `data/processed/item_text_meta.txt`：标题、卖点、简介、类目
- `data/processed/item_text_reviews.txt`：元数据 + 每商品最多 20 条评论

完整评论文件 8.4 GB，脚本用 HTTP Range 取若干个等距区间，默认 8 × 100 MB。区间边界会截断整行，解析失败的行直接丢弃；CDN 偶发断连时脚本会重试并跳过失败区间。抽样只影响内容信号，不影响主方法。

如果只关心主方法（pn-profile）与基线，可以跳过这一步。`run_experiments.py` 检测到文本缺失时会打印提示并跳过 E3/E4/E6。

## 运行实验

所有命令在仓库根目录执行，结果写到 `outputs/`。

### 单元测试

```bash
uv run pytest
```

覆盖指标数值、候选集布局、测试项池过滤、正负画像方向、并列规则、留一法切分。

### 基线

```bash
uv run python scripts/run_baselines.py --users 2000
```

输出 `outputs/baseline_results.md` 与 `.json`。ItemCF 已使用与主实验一致的并列规则。

### 主实验矩阵（E1–E6）

```bash
uv run python scripts/run_experiments.py --users 20000 --tune-users 6000
```

输出 `outputs/experiments.md` 与 `.json`，内容包括：

- E1 基线：热门、ItemCF、ItemCF-all、SVD-MF
- E2 α 扫描与最优 α
- E3 内容模型（元数据 / 评论增强）
- E4 β 扫描与融合
- E5 按历史长度分桶
- E6 评论增强对照
- pn vs itemcf、fusion vs pn 的配对 t 检验

耗时：首次约 2.5–3 分钟（本机实测 155 秒），主要花在 SVD 与 20,000 用户的逐用户打分。逐用户指标缓存在 `outputs/cache/per_user/`，再次运行通常几秒完成。

### 全量排序（E7）

```bash
uv run python scripts/run_full_ranking.py --users 2000
```

输出 `outputs/full_ranking.md`。每个测试项与 61,327 个池内商品比较，排除训练集与验证集已交互商品。2,000 用户约 2.5 分钟。

### 技巧对照（E8）

```bash
uv run python scripts/try_sota_tricks.py --users 2000          # 池内 61,327
uv run python scripts/try_sota_tricks.py --users 2000 --full   # 全库 197,943
```

输出 `outputs/sota_tricks.md`（池内）或调用 `--out` 指定路径。对照二值相似度、IDF 加权、时间衰减、IDF+衰减、与热门度线性混合。

## Demo

仓库内的 `demo/index.html` 已包含生成好的 8 个案例，可直接双击打开。重新生成需要元数据：

```bash
uv run python scripts/build_demo.py --users 8 --scan 15000
uv run python scripts/build_demo_html.py
```

第一步挑选"左栏（ItemCF）前十中踩中 1–3 个用户打过 1–2 星、且条目有标题"的用户，写出 `demo/demo_data.json`；第二步把数据嵌进单文件 HTML。

## 结果与缓存

`outputs/` 默认不进版本库，包含：

| 路径 | 内容 |
| --- | --- |
| `outputs/experiments.md` / `.json` | 主实验表、分桶、配对检验 |
| `outputs/baseline_results.md` / `.json` | 基线 |
| `outputs/full_ranking.md` / `.json` | 全量排序 |
| `outputs/sota_tricks*.md` / `.json` | 技巧对照 |
| `outputs/cache/` | 拟合的模型（pickle）与逐用户结果（npz） |

缓存以"方法名-用户数"为键。**修改打分逻辑后必须改名或删除 `outputs/cache/`**，否则会复用旧结果。项目开发中曾因忘记改名得到过不可比的数字。

## 可复现性说明

- 候选集抽样、用户抽样、SVD 初始化都固定了 seed；
- α、β 只在 seed 7 的 6,000 用户调参集上选择，报告集 seed 0 不参与；
- `uv.lock` 锁定依赖版本；本次文档更新在 uv 环境下重跑了主表、配对检验、全量排序与技巧对照，主表数字与历史记录逐位一致；
- 全量排序的历史版本漏排除了已交互商品，修正后数字从 0.0162 变为 0.0369，详见 [results.md](results.md)。

## 排错

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 下载返回 401 | 数据仓库名少了连字符 | 使用 `McAuley-Lab/Amazon-Reviews-2023` |
| curl 退出码 35 / 区间失败 | HF CDN 断开 | 脚本自动重试并跳过；可减少 `--ranges` 或换时段 |
| `未找到商品文本，跳过内容与融合实验` | 没跑文本步骤 | 按上面第 3 步生成，或忽略该提示 |
| 实验数字与文档差很多 | 复用了旧缓存 | 删除 `outputs/cache/` 重跑 |
| `only 0-dimensional arrays can be converted` | 旧版 NumPy 2 兼容问题 | 已修复；更新脚本即可 |
| 内存不足 | 同时拟合多个 SVD / TF-IDF | 降低 `--users`，或串行执行脚本 |

## 命令行速查

```bash
uv sync
./scripts/download_data.sh [--with-text]
uv run python scripts/prepare_data.py
uv run pytest
uv run python scripts/run_baselines.py --users 2000
uv run python scripts/run_experiments.py --users 20000 --tune-users 6000
uv run python scripts/run_full_ranking.py --users 2000
uv run python scripts/try_sota_tricks.py --users 2000 [--full]
uv run python scripts/build_demo.py --users 8 --scan 15000
uv run python scripts/build_demo_html.py
```