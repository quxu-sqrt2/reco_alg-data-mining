# 修正版原画像案例：单独保存的已核对结果

> 本页是独立的修正版缓存；互动首页使用同一套 15 轮 / 178 对网络，但现场默认前 5 轮 / 62 对，缓存互不混用。

来源：PR #5 的 `d83a414`，沿用 PR #3 的 12 位读者、原始画像、GraphEns top-30 与指标分母。
网络已补回相邻归并比较，完整为 15 轮 / 178 对；页面的 3、4、10 轮都是截断档位。
本次清理没有重新训练或重新调用模型，而是逐案例重算已提交缓存的指标并核对 HTML、JSON 与摘要。

| 档位 | NDCG@10 | 相对同组 GraphEns | Recall@10 |
| --- | ---: | ---: | ---: |
| GraphEns | 0.053931 | — | 0.092023 |
| 3 轮 | 0.083304 | +54.46% | 0.092023 |
| 4 轮 | 0.093288 | +72.98% | 0.092023 |
| 10 轮 | 0.070686 | +31.07% | 0.061089 |

这些是固定 12 案例，不能替代 6,000 人总体结果。4 轮在这组案例上的均值最高，
但没有据此宣布全量最佳或重新挑选案例；10 轮 Recall 下降。
互动页五轮只是速度档位，完整 15 轮结果尚未在本页发布。

摘要：`docs/profile_l2_demo_results.json`。发布一致性核验：`docs/demo_release_audit.json`。
校验命令（仓库根目录）：

```powershell
python scripts/audit_demo_release.py
python -m pytest
node --test tests/test_home_l2_engine.mjs
```

重新推理仍使用 `scripts/replay_profile_l2_demo.py --base <基座目录> --adapter <adapter目录>`。
`--reuse` 会校验源文件摘要；页面元数据清理后摘要可能变化，不要手改缓存哈希绕过校验。

旧版 107 对的说明与成绩保存在 `docs/archive/profile_l2_demo-107-pairs.md`，只供历史追溯。
旧版第一名不动的问题不能与修正版结果混称为“同一比较流程”。
