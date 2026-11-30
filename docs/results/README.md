# 最终结果文件与口径

本目录是当前权威结果索引。修正版 L2 原始 JSON 集中保存在这里，**每份 JSON 同时包含与其 L2 使用同一批排名的新 L1 指标**。此前 L1 文件保留在 `docs/` 原路径，但只作历史参考，不与新 L2 拼接。`manifest.json` 统一记录所有相关文件的角色与 SHA256。

## 当前结果

| 配置 | L1 NDCG@10 | L2 第 3 轮 | L2 第 5 轮 | L2 第 15 轮 | 配对 95% CI |
| --- | ---: | ---: | ---: | ---: | --- |
| Graph-hybrid + stage-3 | 0.0329371 | 0.0351526 | 0.0353103 | **0.0365457** | **[+0.0009184, +0.0063066]** |
| GraphEns + stage-3 | 0.0357550 | 0.0372590 | 0.0377738 | **0.0380084** | [-0.0004279, +0.0049530] |

Graph-hybrid 的提升显著；GraphEns 的点估计提升但 CI 含零，不宣称统计显著。两种 L1 的因子和构造不同，不跨基线归因。

## 文件角色

| 文件 | 内容 |
| --- | --- |
| `benchmark_v2_l2_15r178_hybrid.json` | Graph-hybrid 全量 6000 人、完整 15 轮、配对区间及分片元数据 |
| `benchmark_v2_l2_15r178_ensemble.json` | GraphEns 同口径完整结果 |
| `manifest.json` | 协议、摘要、结果文件和报告/demo 的 SHA256 |
| `../benchmark_v2_results.json` | 历史 L1 结果（非当前统一口径） |
| `../benchmark_v2_selection.json` | 历史 L1 验证集选择 |
| `../benchmark_v2_environment.json` | 历史 L1 运行环境 |
| `../benchmark_v2_feature_audit.json` | 历史 L1 属性特征审计 |
| `../05-图推荐与严格评测.md` | 完整正式实验报告 |

旧 10 轮 / 107 对结果只用于历史追溯，不属于当前权威结果。固定 12 个展示案例的 `docs/profile_l2_demo_results.json` 也不替代这里的 6000 人全量评测。

## 更新与校验

结果或报告变更后，在仓库根目录重新生成清单并运行一致性检查：

```bash
PYTHONPATH=scripts python scripts/build_final_results_manifest.py
PYTHONPATH=src:scripts python -m pytest -q tests/test_final_results_manifest.py tests/test_demo_release.py
```

清单生成和测试会拒绝旧 10/107 schedule、缺失轮次、摘要不一致、文件哈希过期及报告缺项。
