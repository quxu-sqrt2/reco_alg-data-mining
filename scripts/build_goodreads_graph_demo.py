"""Build cases directly from frozen benchmark recommendations, including failures."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recommender.aspects import ASPECTS
from recommender.goodreads import load_goodreads
from recommender.ranking import catalog_eval
from build_goodreads_demo import load_titles


def main():
    root = Path("outputs/benchmark_v2")
    report = json.loads((root / "results.json").read_text(encoding="utf-8"))
    recs, metrics = np.load(root / "recommendations.npz"), np.load(root / "per_user.npz")
    data = load_goodreads("data/processed_goodreads/goodreads.npz")
    ev = catalog_eval(data, "test", cap=report["protocol"]["users"])
    np.testing.assert_array_equal(recs["users"], ev["users"])
    left_name, right_name = "ItemCF-positive", "Graph-hybrid"
    delta = metrics[right_name + "__ndcg@10"] - metrics[left_name + "__ndcg@10"]
    rng = np.random.default_rng(2026)
    chosen, population = [], {}
    for kind, mask, amount in (("改善", delta > 1e-12, 5), ("变差", delta < -1e-12, 3), ("持平", abs(delta) <= 1e-12, 2)):
        indices = np.flatnonzero(mask)
        population[kind] = len(indices)
        chosen.extend((kind, int(i)) for i in np.sort(rng.choice(indices, min(amount, len(indices)), replace=False)))
    titles = load_titles("data/processed_goodreads/book_titles.json", "data/processed_goodreads/books.txt")
    features = np.load("data/processed_goodreads/aspect_features.npz")
    quality = (features["pos"] - features["neg"]) / (features["pos"] + features["neg"] + 3)
    wanted = {int(item) for _, i in chosen for item in recs[right_name][i, :3]}
    evidence = {}
    with open("data/processed_goodreads/reviews_train.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["b"] in wanted and rec["b"] not in evidence:
                evidence[rec["b"]] = rec["text"][:400]
    tr = data["train"]
    cases = []
    for kind, index in chosen:
        u = int(recs["users"][index])
        rows = np.flatnonzero(tr["user"] == u)
        rows = rows[np.argsort(-tr["timestamp"][rows])]
        liked = tr["item"][rows[tr["rating"][rows] >= 4]][:5]
        disliked = tr["item"][rows[tr["rating"][rows] <= 2]][:4]
        lows = set(ev["negative"][index].indices.tolist())
        positives = set(ev["positive"][index].indices.tolist())
        w = features["weights"][u]
        def pack(name):
            return [{"id": int(x), "title": titles.get(int(x), f"书 #{x}"), "dislike": int(x) in lows,
                     "relevant": int(x) in positives, "aspect": round(float(w @ quality[int(x)]), 4)}
                    for x in recs[name][index, :10] if x >= 0]
        left, right = pack(left_name), pack(right_name)
        cases.append({"id": f"案例 {len(cases) + 1}（{kind}）", "user_id": u, "kind": kind,
            "liked": [titles.get(int(x), f"书 #{x}") for x in liked],
            "disliked": [titles.get(int(x), f"书 #{x}") for x in disliked],
            "aspects": [{"name": list(ASPECTS)[j], "w": round(float(w[j]), 3)} for j in np.argsort(-w)[:3] if w[j] > 0],
            "left": left, "right": right,
            "left_ndcg": float(metrics[left_name + "__ndcg@10"][index]),
            "right_ndcg": float(metrics[right_name + "__ndcg@10"][index]),
            "left_low": sum(x["dislike"] for x in left), "right_low": sum(x["dislike"] for x in right),
            "diff": len({x["id"] for x in left} ^ {x["id"] for x in right}),
            "evidence": [{"title": x["title"], "text": evidence.get(x["id"], "无可用训练评论")} for x in right[:3]]})
    baseline, final = report["results"][left_name], report["results"][right_name]
    payload = {"headline": "ItemCF vs 可训练的图推荐融合", "left_label": "ItemCF 正反馈", "right_label": "图推荐融合",
        "right_caption": "图协同表示 + 验证集选定的融合信号", "left_caption": "经典相似度基线",
        "global_summary": f"全体测试用户 {ev['users'].size} 人：NDCG@10 {baseline['ndcg@10']:.4f} → {final['ndcg@10']:.4f}；Recall@200 {baseline['recall@200']:.1%} → {final['recall@200']:.1%}",
        "protocol": f"在 {len(ev['pool'])} 本训练期图书中排序，先剔除训练和验证期已读；评估全部测试期高分书。绿色为测试高分命中，红色为测试低分命中。",
        "sampling": f"按 NDCG@10 变化划分，全体用户分布：{population}。按种子 2026 在三类中随机抽取 5/3/2 人，不按增益挑最好的。",
        "settling": "右侧小数为训练评论属性参考分，并非总推荐分。评论仅提供背景参考，不是对图模型内部决策的因果解释。未观察到的评分不代表安全。",
        "cases": cases}
    Path("demo_goodreads/demo_data.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"population": population, "cases": len(cases)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
