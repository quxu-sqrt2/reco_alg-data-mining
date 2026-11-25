"""跑完整实验矩阵：E1 基线、E2 负反馈、E3 内容、E4 敏感性、E5 分桶、E6 评论。

用法：
    python scripts/run_experiments.py --users 20000 --tune-users 6000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recommender.baselines import ItemCF, Popularity  # noqa: E402
from recommender.data import load_dataset, n_items  # noqa: E402
from recommender.eval import build_eval_set, evaluate_per_user, summarize  # noqa: E402
from recommender.models import ContentModel, Fusion, PNProfile, SVDRating, WithTieBreak  # noqa: E402

COLUMNS = ("users", "ndcg@10", "recall@10", "neg-rate@10", "neg-rate@10|有负反馈", "coverage")


def fmt(value) -> str:
    return str(value) if isinstance(value, int) else f"{value:.4f}"


def row(result: dict) -> str:
    return "| " + result["name"] + " | " + " | ".join(fmt(result[c]) for c in COLUMNS) + " |"


def load_or_build(cache_dir: Path, name: str, builder):
    """拟合一次就缓存，调参和重跑不用每次等 SVD 和 TF-IDF。"""
    path = cache_dir / f"{name}.pkl"
    if path.exists():
        import pickle

        with open(path, "rb") as fh:
            return pickle.load(fh)
    obj = builder()
    cache_dir.mkdir(parents=True, exist_ok=True)
    import pickle

    with open(path, "wb") as fh:
        pickle.dump(obj, fh, protocol=4)
    return obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--users", type=int, default=20000)
    parser.add_argument("--tune-users", type=int, default=6000)
    parser.add_argument("--out", default="outputs/experiments.md")
    parser.add_argument("--cache-dir", default="outputs/cache")
    args = parser.parse_args()
    cache = Path(args.cache_dir)

    t0 = time.time()
    data = load_dataset(args.processed)
    print(f"[{time.time()-t0:.0f}s] 数据读取完成", flush=True)

    report = build_eval_set(data, n_users=args.users, seed=0, min_item_count=20)
    tune = build_eval_set(data, n_users=args.tune_users, seed=7, min_item_count=20)
    print(f"[{time.time()-t0:.0f}s] 候选集：报告 {len(report['users'])} 用户，调参 {len(tune['users'])} 用户", flush=True)

    results: list[dict] = []
    extras: dict = {}
    per_user_dir = cache / "per_user"
    per_user_dir.mkdir(parents=True, exist_ok=True)

    def _key(label: str, evalset: dict) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
        return per_user_dir / f"{safe}-{len(evalset['users'])}.npz"

    def run(model, evalset, label=None):
        """逐用户结果落盘，超时重跑时不用从头打分。"""
        label = label or getattr(model, "name", "model")
        path = _key(label, evalset)
        if path.exists():
            with np.load(path) as bundle:
                per_user = {
                    "ndcg": bundle["ndcg"],
                    "recall": bundle["recall"],
                    "negrate": bundle["negrate"],
                    "has_neg": bundle["has_neg"].astype(bool),
                    "coverage": float(bundle["coverage"]),
                }
            summary = summarize(per_user, label)
            print(f"[{time.time()-t0:.0f}s] {label}: 复用缓存 ndcg={summary['ndcg@10']:.4f}", flush=True)
            return summary, per_user

        per_user = evaluate_per_user(model, evalset, k=10)
        summary = summarize(per_user, label)
        np.savez(
            path,
            ndcg=per_user["ndcg"],
            recall=per_user["recall"],
            negrate=per_user["negrate"],
            has_neg=per_user["has_neg"],
            coverage=np.array([per_user["coverage"]]),
        )
        print(f"[{time.time()-t0:.0f}s] {summary['name']}: ndcg={summary['ndcg@10']:.4f} "
              f"neg={summary['neg-rate@10']:.4f} cov={summary['coverage']:.4f}", flush=True)
        return summary, per_user

    # E1 基线：热门、只看正反馈的 ItemCF、把 1–5 星一律当正反馈的 ItemCF
    counts = np.bincount(data["train"]["item"], minlength=n_items(data)).astype(np.float64)

    def tb(model, name=None):
        """所有方法统一加热门度并列规则，避免并列被候选顺序随机打破。"""
        return WithTieBreak(model, counts, name=name or (getattr(model, "name", "model") + "+热门并列"))

    for model in (
        Popularity(data),
        tb(ItemCF(data), "itemcf"),
        tb(ItemCF(data, min_rating=0.0, name="itemcf-all"), "itemcf-all"),
    ):
        summary, _ = run(model, report)
        results.append(summary)

    print(f"[{time.time()-t0:.0f}s] 拟合 SVD-MF ...", flush=True)
    svd = load_or_build(cache, "svd32", lambda: SVDRating(data, rank=32))
    summary, _ = run(tb(svd, "svd-mf"), report)
    extras["svd_mf"] = summary

    # E2 正负画像，α 在调参集上扫（矩阵只建一次，α 只是打分时的系数）
    print(f"[{time.time()-t0:.0f}s] 正负画像 α 扫描 ...", flush=True)
    pn = load_or_build(cache, "pn", lambda: PNProfile(data, alpha=1.0))
    alpha_grid = [0.0, 0.5, 1.0, 2.0, 3.0]
    alpha_scores = {}
    for alpha in alpha_grid:
        pn.alpha = alpha
        summary, _ = run(tb(pn, f"pn(α={alpha})"), tune)
        alpha_scores[alpha] = summary
    best_alpha = max(alpha_grid, key=lambda a: alpha_scores[a]["ndcg@10"])
    extras["alpha_grid"] = {str(a): alpha_scores[a] for a in alpha_grid}
    extras["best_alpha"] = best_alpha
    print(f"[{time.time()-t0:.0f}s] 最优 α = {best_alpha}", flush=True)

    pn.alpha = best_alpha
    summary, pn_user = run(tb(pn, f"pn(α={best_alpha})"), report)
    results.append(summary)
    extras["alpha_curve"] = alpha_scores  # 敏感性曲线在调参集上完成

    # E3 内容信号：元数据版与评论增强版
    print(f"[{time.time()-t0:.0f}s] 拟合内容模型 ...", flush=True)
    content = load_or_build(
        cache, "content_meta",
        lambda: ContentModel(data, "data/processed/item_text_meta.txt", "data/processed/items.txt"),
    )
    summary, _ = run(tb(content, "content(元数据)"), report)
    results.append(summary)
    print(f"[{time.time()-t0:.0f}s] 拟合评论增强内容模型 ...", flush=True)
    content_rev = load_or_build(
        cache, "content_reviews",
        lambda: ContentModel(data, "data/processed/item_text_reviews.txt", "data/processed/items.txt"),
    )
    summary, content_rev_user = run(tb(content_rev, "content+评论"), report)
    results.append(summary)
    extras["content_meta"] = summary

    # 融合：用更强的评论增强内容信号，β 在调参集上扫
    print(f"[{time.time()-t0:.0f}s] 融合 β 扫描 ...", flush=True)
    beta_grid = [0.25, 0.5, 1.0, 2.0]
    beta_scores = {}
    for beta in beta_grid:
        model = Fusion([(pn, 1.0), (content_rev, beta)], name=f"fusion(β={beta})")
        summary, _ = run(tb(model), tune)
        beta_scores[beta] = summary
    best_beta = max(beta_grid, key=lambda b: beta_scores[b]["ndcg@10"])
    extras["beta_grid"] = {str(b): beta_scores[b] for b in beta_grid}
    extras["best_beta"] = best_beta
    fusion = Fusion([(pn, 1.0), (content_rev, best_beta)], name=f"fusion(β={best_beta})")
    summary, fusion_user = run(tb(fusion), report)
    results.append(summary)

    # E5 按历史长度分桶（复用已算好的 per-user 结果，不重复打分）
    tr = data["train"]
    hist = np.bincount(tr["user"], minlength=int(tr["user"].max()) + 1)
    user_hist = hist[report["users"]]
    edges = np.quantile(user_hist, [0.33, 0.67])
    buckets = {
        "短历史(<={:.0f})".format(edges[0]): user_hist <= edges[0],
        "中历史": (user_hist > edges[0]) & (user_hist <= edges[1]),
        "长历史(>{:.0f})".format(edges[1]): user_hist > edges[1],
    }
    extras["buckets"] = {}
    for label, mask in buckets.items():
        entry = {"users": int(mask.sum())}
        for name, per in (("pn", pn_user), ("content+评论", content_rev_user), ("fusion", fusion_user)):
            entry[name] = {
                "ndcg@10": float(per["ndcg"][mask].mean()),
                "neg-rate@10": float(per["negrate"][mask].mean()),
            }
        extras["buckets"][label] = entry

    # E6 评论增强的对照：同一份元数据文本，加不加评论
    summary_meta_tune, _ = run(tb(content, "content(元数据)"), tune)
    extras["content_meta_tune"] = summary_meta_tune
    summary_rev_tune, _ = run(tb(content_rev, "content+评论"), tune)
    extras["content_reviews_tune"] = summary_rev_tune

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(f"# 实验结果\n\n报告集 {len(report['users'])} 用户（seed 0），调参集 {len(tune['users'])} 用户（seed 7），"
                 f"候选池 {report['n_items']} 个商品。\n\n")
        fh.write("| 方法 | " + " | ".join(COLUMNS) + " |\n")
        fh.write("| --- | " + " | ".join("---" for _ in COLUMNS) + " |\n")
        for summary in results:
            fh.write(row(summary) + "\n")
        fh.write(f"\n最优 α = {best_alpha}，最优 β = {best_beta}。\n\n## 分桶\n\n")
        for label, entry in extras["buckets"].items():
            fh.write(f"**{label}**（{entry['users']} 人）\n\n")
            fh.write("| 方法 | NDCG@10 | neg-rate@10 |\n| --- | --- | --- |\n")
            for name, metrics in entry.items():
                if name == "users":
                    continue
                fh.write(f"| {name} | {metrics['ndcg@10']:.4f} | {metrics['neg-rate@10']:.4f} |\n")
            fh.write("\n")
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump({"results": results, **extras}, fh, ensure_ascii=False, indent=2)
    print(f"written: {out}  （总耗时 {time.time()-t0:.0f}s）")


if __name__ == "__main__":
    main()
