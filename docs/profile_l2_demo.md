# PR #3 原画像 Demo 复跑

本次使用 PR #3 提交 `32376e9f4f03e9456e870f8948794afa0dd423a9` 的
`demo_goodreads/catalog.json`，直接读取它已生成的画像，没有重新调用画像生成模型。

- 保持相同的 12 位用户、每人 GraphEns top-30 的书目及其初始顺序。
- 用户输入为 `case.l2.user_profile`，书目输入为 `case.l2.candidates[].profile`。
- 使用该 JSON 的原始 taste-profile 提示词、本地 StartLux 基座与 stage-3 LoRA。
- 沿用 PR #3 的 107 对、10 轮比较流程，记录预定的第 3、4、10 轮。
- 每对只比较一次、随机调换 A/B、严格胜出才交换；不采用此前的双向平均。
- 固定 NumPy 随机种子 2026。PR 网页使用 `Math.random()`，原来的随机摆放无法逐对还原。
- 用户测试正例总数用于 NDCG/Recall 的分母；标签不进入模型请求。

结果保存在 `docs/profile_l2_demo_results.json`，其中包含源文件、模型权重的 SHA256。
完整比较轨迹位于忽略提交的 `outputs/profile_l2_demo/inference.json`。

打开 `demo_goodreads/catalog_profile.html`，可选择 3、4、10 轮查看本机实测结果。
页面展示缓存，不需要外部推理服务；顶部和表格均使用同一组 12 人的均值。
原始 PR 的 6000 人总体指标保留在输出 JSON 的 `full_test_results` 中，不混作本次结果。
这 12 个展示案例按既有展示规则选出，不是总体效果的无偏估计。

| 档位 | 12 人均值 NDCG@10 | 相对 GraphEns | Recall@10 |
| --- | ---: | ---: | ---: |
| GraphEns 原序 | 0.053931 | — | 0.092023 |
| L2 · 3 轮 | 0.072131 | +33.75% | 0.112857 |
| L2 · 4 轮 | 0.048096 | -10.82% | 0.057301 |
| L2 · 10 轮 | 0.073860 | +36.95% | 0.082238 |

10 轮的 NDCG 上升而 Recall 下降，不能笼统表述为所有指标都提升。

## 复跑

```powershell
& 'D:\虚拟C盘\数据挖掘\project\.venv\Scripts\python.exe' scripts/replay_profile_l2_demo.py `
  --base 'D:\虚拟C盘\数据挖掘\project\outputs\models\StartLux-Decision-0.8B' `
  --adapter 'D:\虚拟C盘\数据挖掘\project\outputs\pairwise_l2\adapter_ep0'
```

增加 `--reuse` 可校验输入摘要后复用推理结果、重建页面。

## 发现的上游问题与本次边界

PR #3 的 `batcherRounds` 漏掉了直接比较相邻元素的递归基例，位置 0 从不参与比较，
所以第一名不能变动。它不是完整的 Batcher 排序网络。本次为了复现原流程保留这一行为；
不能把“对齐 PR #3 流程”说成“排序实现已证明正确”。
Python 流程已与 PR #3 的 JavaScript 调度逐对对拍，均为 10 轮、107 对。

本次也沿用 PR #3 的 GraphEns，而此前原始历史 Demo 使用 Graph-hybrid。
输入、L1 和比较流程都发生变化，不能把前后指标差全部归因于画像。
本次只重跑二代的 12 个案例，未重跑一代或全体 6000 人，也未重新调参。
本机使用 Transformers 的 BF16 推理，与上游优化服务并非逐位一致的执行环境。

针对比较流程、固定随机性、标签不影响排序、候选不增不减和指标分母增加了验证。
