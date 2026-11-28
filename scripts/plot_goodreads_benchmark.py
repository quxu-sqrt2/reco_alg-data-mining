"""Export publication-friendly figures from the frozen benchmark report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    report = json.loads(Path("outputs/benchmark_v2/results.json").read_text(encoding="utf-8"))
    folder = Path("docs/figures")
    folder.mkdir(exist_ok=True)
    names = ["Popularity", "ItemCF-positive", "Shared-fusion", "mf-s2026",
             "lightgcn-s2026", "lightgcn-neg-s2026", "Graph-hybrid-no-aspect", "Graph-hybrid"]
    names = [n for n in names if n in report["results"]]
    labels = [n.replace("-s2026", "").replace("-positive", "+").replace("Graph-hybrid", "Graph fusion") for n in names]
    colors = ["#b0b8bc"] * len(names)
    colors[-1] = "#247b75"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    for ax, metric in zip(axs, ("ndcg@10", "recall@200")):
        values = [[report["results"][f"{n[:-6]}-s{s}"][metric] for s in (2026, 2027, 2028)]
                  if n in ("lightgcn-s2026", "lightgcn-neg-s2026") else [report["results"][n][metric]] for n in names]
        vals = [float(np.mean(v)) for v in values]
        errors = [float(np.std(v, ddof=1)) if len(v) > 1 else 0 for v in values]
        bars = ax.barh(labels, vals, xerr=errors, capsize=3, color=colors)
        ax.bar_label(bars, fmt="%.4f", padding=4)
        ax.set_xlim(0, max(vals) * 1.22)
        ax.set_title(metric.upper())
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.15)
    fig.suptitle(f"Full catalog / multi-positive / {report['protocol']['users']:,} test users\nLightGCN bars: mean +/- SD over 3 seeds")
    fig.savefig(folder / "benchmark_v2.png", dpi=180)
    fig.savefig(folder / "benchmark_v2.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for name, training in report["training"].items():
        if "s2026" in name:
            ax.plot([r["epoch"] for r in training["history"]],
                    [r["valid"]["ndcg@10"] for r in training["history"]], label=name)
    ax.set(xlabel="Epoch", ylabel="Validation NDCG@10", title="Checkpoint selection uses validation only")
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(folder / "training_v2.png", dpi=180)
    plt.close(fig)
    seed_rows = {name: [report["results"][f"{name}-s{s}"]["ndcg@10"] for s in (2026, 2027, 2028)]
                 for name in ("lightgcn", "lightgcn-neg")}
    print(json.dumps({name: {"mean": float(np.mean(x)), "std": float(np.std(x, ddof=1))} for name, x in seed_rows.items()}, indent=2))


if __name__ == "__main__":
    main()
