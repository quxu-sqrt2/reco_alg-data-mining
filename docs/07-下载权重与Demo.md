# 发布权重下载与真实推荐 Demo

2026-11-29。

## 图模型是否排除了未来正例

当前 `train_goodreads_graph.py` 使用 `interactions(data)` 构建训练已读矩阵，
`sample_unobserved` 只排除其中的交互。已读集合包含训练低分项，避免将明确差评混成未知项，
但不读取 valid/test 正例清理训练负例。下载的六个图运行日志均为 `negative_weight=0`、
`hard_topk=0`。

文本 `build_pairwise_evalmimic.py` 则读取 valid∪test 的高分项，排除后构造训练负例。
两条路径使用的信息范围不同，不能把其效果差异全部归因于模型架构。
使用全量正例排除可以作为明确披露的离线设定，但不同方法的比较要说明负采样信息范围，
不能同时称为完全不使用未来标签的时间模拟。

## 已下载的文件

- [DAN666/goodreads-graph-ensemble](https://www.modelscope.cn/models/DAN666/goodreads-graph-ensemble)：
  六组 `factors.npz` 及各自训练日志。
- [DAN666/goodreads-pairwise-l2](https://www.modelscope.cn/models/DAN666/goodreads-pairwise-l2)：
  `adapter_ep0` 的配置、LoRA 权重与说明。

`download_goodreads_weights.py` 共核验 15 个文件的大小和发布方 SHA256，
下载清单在 `outputs/downloaded_weights.json`。图权重位于 `outputs/graph_runs/lgcn*/`，
adapter 位于 `outputs/pairwise_l2/adapter_ep0/`。它们不进入 Git。

adapter 的基座声明为 `model/StartLux-Decision-0.8B`，仅有 adapter 无法独立完成推理。
后续已补齐基座并接入真实文本 L2，见 [L2 Demo 接入说明](08-L2-Demo接入.md)。

## 数据兼容核验

发布日志记录的原始 NPZ 文件 SHA256 与本地文件不同，因此没有声称二进制文件一致。
六组模型分别在本地相同的二代验证协议（2,000 人）重评，NDCG@10 均逐一精确复现
各自 `best_valid_ndcg10`，支持其表示与本地用户、图书索引及验证标签兼容。
核验结果在 `outputs/weights_alignment_audit.json`。

## Demo

运行命令见 README。输出：

- `demo_goodreads/weights.html`：无需服务器、可离线打开的页面；L2 交互使用同目录 `l2.js`。
- `demo_goodreads/weights.json`：由正式推荐数组生成的案例数据。
- `demo_goodreads/catalog.html` / `catalog.json`：独立的二代全库 Demo，复用已有 `benchmark_v2` 结果。
- `outputs/benchmark_v1_graph_six/`：六模型参与的一代评测结果、冻结参数和逐用户推荐。

页面可以独立切换左右算法，包括 MF、各 LightGCN、Graph-hybrid、六模型集成与低分惩罚。
顶部显示全体测试用户的指标，推荐卡片展示单个读者的真实 top-10。
一代按 ItemCF 与 GraphEns-hybrid、二代按 ItemCF 与 Graph-hybrid 的 NDCG 差异
划分改善、变差、持平，固定种子各随机取最多四人；
完整用户分布也在页面中公开，不能把案例提升当成总体提升。

绿色与红色标记来自测试期已观察的高分、低分，未标记不代表安全。
书评摘录只来自训练评论，是阅读参考，不宣称它解释了图模型的具体决策。

为保持旧实验可复现，使用 `--selection` 时只加载冻结文件里列出的模型；
新增权重不会改变旧实验所用的模型集合，集成成员也会自动读取冻结配置。

## 本轮六模型一代结果

实际测试 5,564 人，24 个方法/运行共用相同候选。验证选中的单图模型为
`lgcn-d256x2`。下面是同一轮、相同对照下的点估计，不替代二代全库结果。

| 方法 | NDCG@10 | 相对 ItemCF 提升 |
| --- | --- | --- |
| ItemCF-positive | 0.35373 | — |
| Graph-hybrid | 0.41056 | +16.07% |
| GraphEns，六个发布模型 | 0.41623 | +17.67% |
| GraphEns-hybrid，六个发布模型 | 0.41779 | +18.11% |

完整结果与配对区间见 [六模型摘要](benchmark_v1_six_results.json)，
参数见 [冻结选择](benchmark_v1_six_selection.json)。
[下载清单](downloaded_weights_manifest.json) 与 [兼容核验](weights_alignment_audit.json) 已归档。

Demo 在 Chrome 无头浏览器中验证了算法切换、案例切换、同模型零差异对照、
24 个选项与 12 个案例的完整渲染；390px 手机宽度没有横向溢出，无 JavaScript 异常。
抽样案例共包含 2,880 条推荐卡片，均检查了书目唯一性与正负标签互斥。

展示页修订：删除用户指定的实现说明段落；一代默认比较六模型融合，顶部突出
**+18.11%**（0.35373 → 0.41779）。二代单独使用已归档的全库 Graph-hybrid 结果，
显示 **+9.13%**，没有将一代增益移用到二代。两页支持算法、案例与页面切换。
生成二代使用 `python scripts/build_goodreads_weights_demo.py --protocol 2`。
