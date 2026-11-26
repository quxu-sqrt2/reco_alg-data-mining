"""跑热门与 ItemCF 基线，输出对比表。

与主实验一致，ItemCF 使用"候选集内 min-max + 热门先验"打破并列。

用法：
    uv run python scripts/run_baselines.py --users 2000     # 快速验证
    uv run python scripts/run_baselines.py --users all      # 全量
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from recommender.baselines import ItemCF, Popularity
from recommender.data import load_dataset, n_items
from recommender.eval import build_eval_set, evaluate
from recommender.models import WithTieBreak

COLUMNS = (
    "users",
    "users-with-neg",
    "ndcg@10",
    "recall@10",
    "neg-rate@10",
    "neg-rate@10|有负反馈",
    "coverage",
)


def _fmt(value) -> str:
    return str(value) if isinstance(value, int) else f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--users", default="20000", help="参与评估的用户数，或 all")
    parser.add_argument("--n-neg", type=int, default=99)
    parser.add_argument("--min-item-count", type=int, default=20)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default="outputs/baseline_results.md")
    args = parser.parse_args()

    n_users = None if args.users == "all" else int(args.users)
    data = load_dataset(args.processed)
    evalset = build_eval_set(
        data, n_neg=args.n_neg, n_users=n_users, min_item_count=args.min_item_count
    )
    print(
        f"候选池 {evalset['n_items']} 个商品（训练集评分 >= {args.min_item_count}），"
        f"评估用户 {len(evalset['users'])}，候选集总长度 {len(evalset['items'])}"
    )

    counts = np.bincount(data["train"]["item"], minlength=n_items(data)).astype(np.float64)
    results = {}
    for model in (Popularity(data), WithTieBreak(ItemCF(data), counts, name="itemcf")):
        metrics = evaluate(model, evalset, k=args.k)
        results[model.name] = metrics
        print(model.name, json.dumps(metrics, ensure_ascii=False))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(f"# 基线结果\n\n评估用户 {len(evalset['users'])}，候选池 {evalset['n_items']} 个商品，候选集 = 负反馈商品 + {args.n_neg} 个随机未交互商品 + 测试项，k={args.k}。\n\n")
        fh.write("| 方法 | " + " | ".join(COLUMNS) + " |\n")
        fh.write("| --- | " + " | ".join("---" for _ in COLUMNS) + " |\n")
        for name, m in results.items():
            fh.write("| " + name + " | " + " | ".join(_fmt(m[c]) for c in COLUMNS) + " |\n")
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
