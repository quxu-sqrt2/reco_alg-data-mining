# 项目现状（2026-11-28，严格评测版）

课程项目“图协同推荐中的负反馈与评论属性研究”。本轮已完成评测修复、真实 GPU 训练、三种子对照、全库评测、置信区间与 Demo 更新。

## 当前结果

| 方法 | NDCG@10 | Recall@10 | Recall@20 | Recall@200 | 已知低分命中@10 | 覆盖率@10 |
| --- | --- | --- | --- | --- | --- | --- |
| ItemCF-positive | 0.03072 | 0.03189 | 0.05382 | 0.21666 | 0.00153 | 0.26606 |
| lightgcn-s2028 | 0.03197 | 0.03414 | 0.05963 | 0.25693 | 0.00143 | 0.14764 |
| Graph-hybrid-no-aspect | 0.03330 | 0.03487 | 0.05826 | 0.24141 | 0.00162 | 0.23286 |
| Graph-hybrid | 0.03353 | 0.03470 | 0.05884 | 0.24183 | 0.00160 | 0.22615 |

主模型相对 ItemCF 的 NDCG@10 变化为 +9.13%，绝对 Δ=+0.00280，95% CI [+0.00181, +0.00378]。区间不包含零。

固定协同融合权重后，属性的额外 ΔNDCG@10=+0.00023，95% CI [-0.00006, +0.00053]。区间包含零，属性的独立贡献证据不足。

三种子 LightGCN 的 NDCG@10 为 0.03292 ± 0.00083；低分损失版本为 0.03151 ± 0.00017（均值 ± 样本标准差）。

三种子已观察低分命中率均值：基础图模型 0.1517%，低分损失版本 0.0833%。这衡量已知低分命中，不等于总体踩雷概率。

主模型覆盖率从 ItemCF 的 26.61% 降至 22.61%；显式低分损失降低已知低分命中，但相对基础图模型的 NDCG 均值下降约 4.28%。准确性和避雷存在取舍。

正式解释、完整消融、分组与限制见 `docs/05-图推荐与严格评测.md`。旧版 0.3039 等结果存在验证/测试隔离错误，不再作为正式结论。

## 算法与流程

1. 原 Goodreads 时间切分保持不变，训练 1,061,904 条、验证 100,360 条、测试 78,146 条。
2. 训练 64 维 BPR-MF、两层 LightGCN、显式低分损失 LightGCN；图模型与低分版本各重复三个种子，共七个正式运行。
3. 仅 valid 选择检查点与融合权重；冻结 JSON 后，在 23,551 本训练期图书上排名。屏蔽已读后取 top-K，不插入答案。
4. 固定 6,000 测试用户，评价全部 40,421 个高分正例。报告准确性、已知低分命中、覆盖率、种子波动、配对 bootstrap 和分组。
5. Demo 直接读取正式推荐结果，按 NDCG 变化分类，以固定种子随机抽改善 5 人、变差 3 人、持平 2 人；附训练评论参考。

## 实际运行与产物

- 已在 `apex-llm` 的一张 A6000 上完成训练。服务器工作目录 `/tmp/goodreads-pqx-20261128`；所有正式权重和结果已取回本地。
- `outputs/graph_runs/*/factors.npz`：可直接用于打分的用户/图书表示；`checkpoint.pt`：原始嵌入；`training.json`：超参数与每 5 轮验证记录。
- `outputs/benchmark_v2/results.json`：完整结果与训练记录；`per_user.npz`：逐用户指标；`recommendations.npz`：逐用户 top-200。
- `docs/benchmark_v2_results.json`、`benchmark_v2_selection.json`、`benchmark_v2_environment.json`：适合提交版本库的摘要、冻结参数与环境。
- `docs/figures/benchmark_v2.png`、`training_v2.png`：对比与训练曲线。
- `demo_goodreads/index.html`：可离线打开的静态真实案例 Demo。
- 训练评论核验 866,181 条全部匹配训练交互；服务器 31 项测试通过，覆盖 GPU/CPU 排序一致性与真实评测路径。

## 复现

完整步骤见 README.md。已有本地数据和权重时，在装有训练依赖的 GPU 环境重新评价冻结配置：

```bash
python scripts/run_goodreads_benchmark.py --runs outputs/graph_runs --selection docs/benchmark_v2_selection.json
python scripts/build_goodreads_graph_demo.py
python scripts/build_goodreads_demo_html.py
python scripts/plot_goodreads_benchmark.py
pytest
```

模型和数据按原仓库约定不进入 Git；本地输出均已保留。AI 使用过程见 `docs/ai-log/2026-11-28-评测修复与图推荐训练.md`。
