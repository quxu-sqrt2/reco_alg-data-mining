"""Generate bilingual poster charts from the formal Goodreads benchmark JSON."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

SKILL_SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "poster_assets"
DATA = ROOT / "docs" / "benchmark_v2_results.json"
COLORS = {
    "gray": "#9CAAB3", "light_gray": "#DCE5E8", "blue": "#3B6FA0",
    "gold": "#D89A24", "teal": "#16877C", "light_teal": "#DCEFEB",
    "coral": "#D95B4B", "navy": "#16324B",
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Microsoft YaHei", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#71818B", "axes.labelcolor": "#394A56",
    "xtick.color": "#526572", "ytick.color": "#263640", "text.color": "#263640",
})


def save(fig, name, *, row_groups=None):
    """Export editable vector assets and run the render-time alignment gate."""
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=OUT / name.replace(".svg", ".alignment.json"),
        overlay_svg=OUT / name.replace(".svg", ".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        row_groups=row_groups,
        strict=True,
    )
    fig.savefig(OUT / name, format="svg", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / name.replace(".svg", ".pdf"), format="pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / name.replace(".svg", ".png"), format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _seed_values(results, prefix, metric):
    return np.asarray([results[f"{prefix}-s{seed}"][metric] for seed in (2026, 2027, 2028)])


def performance(data, lang):
    """Three aligned benchmark panels: quality, retrieval depth, and breadth."""
    r = data["results"]
    methods = [
        ("Popularity", "Popularity"), ("BPR-MF", "mf-s2026"),
        ("ItemCF+", "ItemCF-positive"), ("Shared-fusion", "Shared-fusion"),
        ("LightGCN + Neg", "lightgcn-neg"), ("LightGCN (3-seed)", "lightgcn"),
        ("Graph-hybrid", "Graph-hybrid"),
    ]
    panels = [
        ("ndcg@10", "Ranking quality", "排序质量", "NDCG@10"),
        ("recall@200", "Long-list retrieval", "长列表召回", "Recall@200"),
        ("coverage@10", "Catalog breadth", "目录覆盖", "Coverage@10"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.65), sharey=True)
    y = np.arange(len(methods))[::-1]
    for panel_index, (ax, (metric, title_en, title_zh, xlabel)) in enumerate(zip(axes, panels)):
        values, errors = [], []
        for _, key in methods:
            if key in {"lightgcn", "lightgcn-neg"}:
                vals = _seed_values(r, key, metric)
                values.append(vals.mean())
                errors.append(vals.std(ddof=1))
            else:
                values.append(r[key][metric])
                errors.append(0.0)
        values, errors = np.asarray(values), np.asarray(errors)
        ax.axhspan(-0.42, 0.42, color=COLORS["light_teal"], alpha=0.75, zorder=0)
        label_offset = {"ndcg@10": 0.0016, "recall@200": 0.015, "coverage@10": 0.008}[metric]
        for yi, value, err, (label, _) in zip(y, values, errors, methods):
            proposed = label == "Graph-hybrid"
            negative = label == "LightGCN + Neg"
            color = COLORS["teal"] if proposed else COLORS["coral"] if negative else COLORS["blue"] if label in {"ItemCF+", "LightGCN (3-seed)"} else COLORS["gray"]
            ax.hlines(yi, 0, value, color=color, lw=2.7 if proposed else 1.8, alpha=0.9)
            ax.errorbar(value, yi, xerr=err if err else None, fmt="o", ms=7.8 if proposed else 5.2,
                        color=color, ecolor=color, elinewidth=1.5, capsize=3, zorder=3)
            if proposed:
                ax.text(value + label_offset, yi + 0.42, f"{value:.4f}", color=COLORS["teal"], fontsize=9.2,
                        fontweight="bold", ha="left", va="bottom")
        if panel_index == 0:
            ax.set_yticks(y, [m[0] for m in methods], fontsize=9.4)
            ax.get_yticklabels()[-1].set_color(COLORS["teal"])
            ax.get_yticklabels()[-1].set_fontweight("bold")
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        ax.set_title(title_en if lang == "en" else title_zh, fontsize=12.4, fontweight="bold", color=COLORS["navy"], pad=8)
        ax.set_xlabel(xlabel, fontsize=10.2, fontweight="bold")
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.text(-0.07, 1.04, "abc"[panel_index], transform=ax.transAxes, fontsize=12, fontweight="bold")
    axes[0].set_xlim(0, 0.044)
    axes[1].set_xlim(0, 0.31)
    axes[2].set_xlim(0, 0.31)
    fig.subplots_adjust(left=0.16, right=0.995, bottom=0.19, top=0.84, wspace=0.24)
    save(fig, f"performance_{lang}.svg", row_groups=[["a", "b", "c"]])


def tradeoff(data, lang):
    """Accuracy-safety frontier with seed-level points and the mean trade-off arrow."""
    r = data["results"]
    fig, ax = plt.subplots(figsize=(10.8, 4.05))
    ax.axvspan(0.0327, 0.0352, color="#EAF4EF", alpha=0.8, zorder=0)
    ax.axhspan(0.055, 0.11, color="#EAF4EF", alpha=0.8, zorder=0)
    for prefix, color in (("lightgcn", COLORS["blue"]), ("lightgcn-neg", COLORS["coral"])):
        xs = _seed_values(r, prefix, "ndcg@10")
        ys = _seed_values(r, prefix, "observed-low-hit@10") * 100
        ax.scatter(xs, ys, s=30, color=color, alpha=0.32, edgecolor="none", zorder=2)
        ax.errorbar(xs.mean(), ys.mean(), xerr=xs.std(ddof=1), yerr=ys.std(ddof=1), fmt="o", ms=9,
                    color=color, ecolor=color, capsize=4, elinewidth=1.7, zorder=4)
    single = [
        ("ItemCF+", "ItemCF-positive", "s", COLORS["blue"], (-0.00075, -0.020)),
        ("Shared-fusion", "Shared-fusion", "^", COLORS["gray"], (-0.00072, 0.012)),
        ("Graph-hybrid", "Graph-hybrid", "D", COLORS["teal"], (0.00012, 0.010)),
    ]
    for label, key, marker, color, offset in single:
        x, y = r[key]["ndcg@10"], r[key]["observed-low-hit@10"] * 100
        ax.scatter(x, y, s=105, marker=marker, color=color, edgecolor="white", linewidth=1.1, zorder=5)
        ax.text(x + offset[0], y + offset[1], label, fontsize=10.2, fontweight="bold", color=color)
    base_x = _seed_values(r, "lightgcn", "ndcg@10").mean()
    base_y = _seed_values(r, "lightgcn", "observed-low-hit@10").mean() * 100
    neg_x = _seed_values(r, "lightgcn-neg", "ndcg@10").mean()
    neg_y = _seed_values(r, "lightgcn-neg", "observed-low-hit@10").mean() * 100
    ax.annotate("", xy=(neg_x, neg_y), xytext=(base_x, base_y), arrowprops=dict(arrowstyle="-|>", lw=3, color=COLORS["coral"]))
    note = "-45.1% low-hit\n-4.28% NDCG" if lang == "en" else "low-hit 降低 45.1%\nNDCG 降低 4.28%"
    ax.text(0.03415, 0.095, note,
            fontsize=10.2, fontweight="bold", color=COLORS["coral"], ha="left", va="center")
    ax.text(0.0349, 0.066, "Ideal region\nhigher NDCG, lower low-hit" if lang == "en" else "理想区域\n更高 NDCG，更低 low-hit",
            color=COLORS["teal"], fontsize=9.6, fontstyle="italic", ha="right")
    ax.set_xlim(0.0297, 0.0352)
    ax.set_ylim(0.055, 0.185)
    ax.set_xlabel("Ranking quality - NDCG@10 (higher is better)" if lang == "en" else "排序质量 - NDCG@10（越高越好）", fontsize=10.8, fontweight="bold")
    ax.set_ylabel("Observed low-hit@10 (%)\n(lower is better)" if lang == "en" else "已观测 low-hit@10（%）\n（越低越好）", fontsize=10.8, fontweight="bold")
    ax.grid(False)
    ax.set_title("Accuracy-safety frontier - dots show three seeds" if lang == "en" else "准确率-避雷前沿 - 浅色点为三个随机种子", fontsize=12.8, fontweight="bold", color=COLORS["navy"], pad=10)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.2, top=0.84)
    save(fig, f"tradeoff_{lang}.svg")


def effects(data, lang):
    """Full paired-bootstrap forest plot using formal full-catalog comparisons."""
    boot = data["paired_bootstrap"]
    rows = [
        ("Graph-hybrid vs ItemCF+", "Graph-hybrid vs ItemCF-positive", "hero"),
        ("No-aspect hybrid vs ItemCF+", "Graph-hybrid-no-aspect vs ItemCF-positive", "hero"),
        ("LightGCN-2026 vs ItemCF+", "lightgcn-s2026 vs ItemCF-positive", "support"),
        ("LightGCN-2027 vs ItemCF+", "lightgcn-s2027 vs ItemCF-positive", "support"),
        ("LightGCN-2028 vs ItemCF+", "lightgcn-s2028 vs ItemCF-positive", "support"),
        ("Review aspects within hybrid", "Graph-hybrid vs no-aspect", "neutral"),
        ("Shared-fusion vs ItemCF+", "Shared-fusion vs ItemCF-positive", "neutral"),
        ("BPR-MF vs ItemCF+", "mf-s2026 vs ItemCF-positive", "negative"),
    ]
    if lang == "zh":
        labels = ["Graph-hybrid 相对 ItemCF+", "无属性融合 相对 ItemCF+", "LightGCN-2026 相对 ItemCF+",
                  "LightGCN-2027 相对 ItemCF+", "LightGCN-2028 相对 ItemCF+", "评论属性的融合内增量",
                  "Shared-fusion 相对 ItemCF+", "BPR-MF 相对 ItemCF+"]
        rows = [(labels[i], key, kind) for i, (_, key, kind) in enumerate(rows)]
    fig, ax = plt.subplots(figsize=(10.9, 5.0))
    y = np.arange(len(rows))[::-1]
    ax.axvspan(-0.0012, 0.0012, color="#F1F4F5", zorder=0)
    ax.axvline(0, color="#596A75", lw=1.1, ls="--")
    for yi, (label, key, kind) in zip(y, rows):
        delta = boot[key]["delta"]
        low, high = boot[key]["ci95"]
        color = COLORS["teal"] if kind == "hero" else COLORS["blue"] if kind == "support" else COLORS["coral"] if kind == "negative" else COLORS["gray"]
        marker = "D" if kind == "support" else "s" if kind == "negative" else "o"
        ax.errorbar(delta, yi, xerr=[[delta - low], [high - delta]], fmt=marker, ms=7.3 if kind == "hero" else 6,
                    color=color, ecolor=color, capsize=3.5, elinewidth=1.8, zorder=3)
        ax.text(0.0062, yi, f"{delta:+.5f} [{low:+.5f}, {high:+.5f}]", va="center",
                fontsize=8.9, color=color, fontweight="bold" if kind == "hero" else "normal")
    ax.set_yticks(y, [row[0] for row in rows], fontsize=9.2)
    ax.set_xlim(-0.0097, 0.0115)
    ax.set_xticks([-0.008, -0.004, 0, 0.004])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("Paired-bootstrap ΔNDCG@10 (2,000 resamples; n = 6,000 users)" if lang == "en" else "配对 bootstrap ΔNDCG@10（2,000 次重采样；n = 6,000 用户）", fontsize=10.2, fontweight="bold")
    ax.grid(axis="x", color=COLORS["light_gray"], lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Effect sizes and 95% confidence intervals" if lang == "en" else "效应量与 95% 置信区间", fontsize=12.8, fontweight="bold", color=COLORS["navy"], pad=9)
    fig.subplots_adjust(left=0.29, right=0.98, bottom=0.17, top=0.87)
    save(fig, f"effects_{lang}.svg")


def _load_git_json(path: str):
    """Prefer the bundled frozen artifact; use origin/main for older checkouts."""
    local = ROOT / path
    if local.exists():
        return json.loads(local.read_text(encoding="utf-8"))
    try:
        raw = subprocess.check_output(
            ["git", "show", f"origin/main:{path}"], cwd=ROOT, text=True, encoding="utf-8"
        )
        return json.loads(raw)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return json.loads((ROOT / path).read_text(encoding="utf-8"))


def l2_rounds(hybrid, ensemble, lang="en"):
    """Formal 15-round trajectory for the two frozen L1 candidate sources."""
    fig, ax = plt.subplots(figsize=(11.4, 4.2))
    for data, label, color, marker in (
        (hybrid, "Graph-hybrid + stage-3", COLORS["teal"], "o"),
        (ensemble, "GraphEns + stage-3", COLORS["blue"], "s"),
    ):
        rounds = np.arange(0, 16)
        values = np.asarray([data["l1"]["ndcg@10"]] + [x["ndcg@10"] for x in data["round_metrics"]])
        ax.plot(rounds, values, color=color, lw=2.7, marker=marker, ms=4.8,
                markevery=[0, 3, 5, 10, 15], label=label, zorder=3)
        ax.scatter([15], [values[-1]], s=74, color=color, edgecolor="white", lw=1.1, zorder=5)
        ax.text(15.35, values[-1], f"{values[-1]:.4f}", color=color, fontsize=11.4,
                fontweight="bold", va="center")
    ax.axvline(0, color=COLORS["gray"], lw=1.1, ls="--")
    ax.text(0.15, 0.03225, "Frozen L1", color=COLORS["gray"], fontsize=10.4, fontweight="bold")
    ax.set_xlim(-0.35, 16.4)
    ax.set_ylim(0.0320, 0.0386)
    ax.set_xticks([0, 1, 3, 5, 7, 9, 11, 13, 15])
    ax.tick_params(axis="both", labelsize=11.5)
    ax.set_xlabel("Batcher network round (178 comparisons over 15 rounds)", fontsize=11.7, fontweight="bold")
    ax.set_ylabel("NDCG@10", fontsize=11.7, fontweight="bold")
    ax.set_title("Ranking quality across the complete reranking network", fontsize=14.5,
                 fontweight="bold", color=COLORS["navy"], pad=10)
    ax.grid(False)
    ax.legend(frameon=False, ncol=2, loc="lower right", fontsize=10.6)
    fig.subplots_adjust(left=0.09, right=0.94, bottom=0.19, top=0.84)
    save(fig, f"l2_rounds_{lang}.svg")


def l2_metric_shifts(hybrid, ensemble, lang="en"):
    """Paired L1-to-L2 movement across accuracy, exposure and breadth metrics."""
    metrics = [
        ("ndcg@10", "NDCG@10", True), ("recall@10", "Recall@10", True),
        ("recall@20", "Recall@20", True),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65))
    for idx, (ax, (key, label, _)) in enumerate(zip(axes, metrics)):
        pair_values = []
        for x, data, color, name in (
            (0, hybrid, COLORS["teal"], "Hybrid"),
            (1, ensemble, COLORS["blue"], "GraphEns"),
        ):
            before, after = data["l1"][key], data["l2"][key]
            if key == "observed-low-hit@10":
                before, after = before * 100, after * 100
            pair_values.append((x, before, after, color))
            ax.bar([x - 0.18, x + 0.18], [before, after], width=0.30,
                   color=[COLORS["gray"], color], zorder=2)
        all_values = np.asarray([value for _, before, after, _ in pair_values for value in (before, after)])
        spread = max(float(np.ptp(all_values)), abs(float(all_values.mean())) * 0.015, 1e-5)
        ax.set_ylim(0, float(all_values.max() * 1.36))
        for x, before, after, color in pair_values:
            pct = (after / before - 1) * 100
            ax.text(x, max(before, after) + 0.07 * all_values.max(), f"{pct:+.1f}%",
                    ha="center", va="bottom", fontsize=11.5, color=color, fontweight="bold")
        ax.set_title(label, fontsize=11.6, fontweight="bold", color=COLORS["navy"], pad=8)
        ax.set_xticks([0, 1], ["Hybrid", "GraphEns"], fontsize=11)
        ax.tick_params(axis="y", labelsize=10.5)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.grid(False)
        ax.text(-0.12, 1.05, "abcde"[idx], transform=ax.transAxes, fontsize=12.8, fontweight="bold")
    handles = [mpl.patches.Patch(color=COLORS["gray"], label="Without L2"),
               mpl.patches.Patch(color=COLORS["teal"], label="Hybrid + L2"),
               mpl.patches.Patch(color=COLORS["blue"], label="GraphEns + L2")]
    fig.legend(handles=handles, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.01), fontsize=10.5)
    fig.suptitle("Without vs with L2 · frozen candidate sources", fontsize=14.5,
                 fontweight="bold", color=COLORS["navy"], y=0.98)
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.24, top=0.79, wspace=0.34)
    save(fig, f"l2_metrics_{lang}.svg", row_groups=[["a", "b", "c"]])


def poster_ablation(data):
    """Component and explicit-negative ablations from the L1 benchmark."""
    r = data["results"]
    fig, axes = plt.subplots(3, 1, figsize=(10.0, 6.3))
    neg = [_seed_values(r, prefix, "observed-low-hit@10") * 100
           for prefix in ("lightgcn", "lightgcn-neg")]
    groups = [
        (["Selected graph", "+ ItemCF", "+ Review aspects"],
         [r[data["selection"]["graph_run"]]["ndcg@10"],
          r["Graph-hybrid-no-aspect"]["ndcg@10"], r["Graph-hybrid"]["ndcg@10"]],
         "Fusion components · NDCG@10", None, .040, "NDCG@10"),
        (["Base LightGCN", "+ Negative loss"],
         [float(v.mean()) for v in neg],
         "Neg Hit@10 ↓: 0.1517% → 0.0833% (−45.1%)",
         [float(v.std(ddof=1)) for v in neg], .20, "Known low-rated hits (% of recommendation slots)"),
        (["Base LightGCN", "+ Negative loss"],
         [data["seed_statistics"]["lightgcn"]["ndcg_mean"],
          data["seed_statistics"]["lightgcn-neg"]["ndcg_mean"]],
         "NDCG@10 ↑: 0.03292 → 0.03151 (−4.3%)",
         [data["seed_statistics"]["lightgcn"]["ndcg_sd"],
          data["seed_statistics"]["lightgcn-neg"]["ndcg_sd"]], .040, "NDCG@10 · 3-seed mean ± sample SD"),
    ]
    for idx, (ax, (labels, values, title, errors, xmax, xlabel)) in enumerate(zip(axes, groups)):
        y = np.arange(len(labels))[::-1]
        colors = [COLORS["gray"], COLORS["blue"], COLORS["teal"]][:len(labels)]
        ax.barh(y, values, color=colors, height=.5, xerr=errors, capsize=4)
        for yy, value, err in zip(y, values, errors or [0]*len(values)):
            ax.text(value + err + .015*xmax, yy, f"{value:.4f}%" if idx == 1 else f"{value:.5f}", va="center", fontsize=11, fontweight="bold")
        ax.set_yticks(y, labels, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold", color=COLORS["navy"], pad=12)
        ax.set_xlim(0, xmax)
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=11)
        ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=.25, right=.96, bottom=.09, top=.93, hspace=1.05)
    save(fig, "poster_ablation.svg")


def l2_effects(hybrid, ensemble, lang="en"):
    """Paired-bootstrap effect sizes for the two current formal L2 comparisons."""
    rows = [("Graph-hybrid + stage-3", hybrid, COLORS["teal"]),
            ("GraphEns + stage-3", ensemble, COLORS["blue"])]
    fig, ax = plt.subplots(figsize=(9.2, 3.2))
    ax.axvspan(-0.00055, 0.00055, color="#F1F4F5", zorder=0)
    ax.axvline(0, color="#596A75", lw=1.1, ls="--")
    for yi, (label, data, color) in enumerate(rows[::-1]):
        effect = data["paired_ndcg@10"]
        delta, (low, high) = effect["delta"], effect["ci95"]
        ax.errorbar(delta, yi, xerr=[[delta-low], [high-delta]], fmt="o", ms=8,
                    color=color, ecolor=color, capsize=4, elinewidth=2.0, zorder=3)
        ax.text(0.00715, yi, f"{delta:+.5f}  [{low:+.5f}, {high:+.5f}]",
                va="center", fontsize=10.5, color=color, fontweight="bold")
    ax.set_yticks([0, 1], [rows[1][0], rows[0][0]], fontsize=10.9)
    ax.set_xlim(-0.0011, 0.0115)
    ax.tick_params(axis="x", labelsize=11.5)
    ax.set_xlabel("Paired ΔNDCG@10, L2 - L1 (2,000 bootstrap resamples; n = 6,000)",
                  fontsize=10.9, fontweight="bold")
    ax.set_title("Paired effect sizes and 95% confidence intervals", fontsize=14,
                 fontweight="bold", color=COLORS["navy"], pad=9)
    ax.grid(False)
    fig.subplots_adjust(left=0.24, right=0.98, bottom=0.24, top=0.82)
    save(fig, f"l2_effects_{lang}.svg")


def poster_discussion(data, hybrid, ensemble):
    """Four compact, complementary panels without manipulating effect sizes."""
    r = data["results"]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.8))
    a, b, c, d = axes.flat
    vals = [r[data["selection"]["graph_run"]]["ndcg@10"],
            r["Graph-hybrid-no-aspect"]["ndcg@10"], r["Graph-hybrid"]["ndcg@10"]]
    a.scatter(vals, [2, 1, 0], color=COLORS["teal"], s=55, zorder=3)
    a.set_yticks([2, 1, 0], ["Graph", "+ ItemCF", "+ Aspects"], fontsize=10)
    a.set_xlim(.0315, .0348)
    for yy, value in zip([2, 1, 0], vals):
        a.text(value+.00012, yy+.13, f"{value:.5f}", fontsize=9.5, color=COLORS["teal"])
    a.set_title("Fusion: +4.9% NDCG vs graph", fontsize=11.5, fontweight="bold")
    a.set_xlabel("Fusion Signal Ablation\nNDCG@10 · zoomed axis (not zero-based)", fontsize=11.5, fontweight="bold")
    a.set_ylim(-.5, 2.6)
    for ax, key, scale, title, xlabel in [
        (b, "observed-low-hit@10", 100, "Neg Hit ↓45.1%", "Negative-Loss Ablation: Low-Rating Hits\nKnown low-hit@10 (%) · lower is better"),
        (c, "ndcg@10", 1, "NDCG ↓4.3%: smaller relative change", "Negative-Loss Ablation: NDCG@10\nNDCG@10 · zero-based axis"),
    ]:
        samples = [_seed_values(r, prefix, key)*scale for prefix in ("lightgcn", "lightgcn-neg")]
        means = [float(v.mean()) for v in samples]
        errors = [float(v.std(ddof=1)) for v in samples]
        xmax = .21 if scale == 100 else .042
        ax.barh([1, 0], means, xerr=errors, capsize=3,
                color=[COLORS["gray"], COLORS["blue"]], height=.46)
        ax.set_yticks([1, 0], ["Base", "+ Neg loss"], fontsize=10)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-.6, 1.7)
        for yy, mean, error in zip([1, 0], means, errors):
            ax.text(mean+error+.012*xmax, yy+.25,
                    f"{mean:.4f}%" if scale == 100 else f"{mean:.5f}", fontsize=9)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=11.5, fontweight="bold")
    for item, label, color in [(hybrid, "Hybrid", COLORS["teal"]), (ensemble, "GraphEns", COLORS["blue"])]:
        values = [item["l1"]["ndcg@10"]]+[v["ndcg@10"] for v in item["round_metrics"]]
        d.plot(range(16), values, lw=1.8, color=color, label=label, marker="o", ms=3)
    d.set_title("Batcher rounds · 178 pairs / user", fontsize=11.5, fontweight="bold")
    d.set_xlabel("L2 Reranking Round Ablation\nRound (0 = without L2)", fontsize=11.5, fontweight="bold")
    d.set_ylabel("NDCG@10", fontsize=9)
    d.set_xticks([0, 5, 10, 15])
    d.set_ylim(.032, .039)
    d.legend(frameon=False, loc="lower right", fontsize=9)
    for idx, ax in enumerate(axes.flat):
        ax.text(-.10, 1.12, "abcd"[idx], transform=ax.transAxes, fontsize=12, fontweight="bold")
        ax.tick_params(labelsize=9, axis="both")
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3)) if idx != 3 else None
        ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=.12, right=.98, bottom=.12, top=.90, wspace=.46, hspace=.80)
    save(fig, "poster_ablation.svg", row_groups=[["a", "b"], ["c", "d"]])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA.read_text(encoding="utf-8"))
    for lang in ("en", "zh"):
        performance(data, lang)
        tradeoff(data, lang)
        effects(data, lang)
    hybrid = _load_git_json("docs/results/benchmark_v2_l2_15r178_hybrid.json")
    ensemble = _load_git_json("docs/results/benchmark_v2_l2_15r178_ensemble.json")
    l2_rounds(hybrid, ensemble)
    l2_metric_shifts(hybrid, ensemble)
    l2_effects(hybrid, ensemble)
    poster_discussion(data, hybrid, ensemble)
    print("built bilingual poster charts from", DATA)


if __name__ == "__main__":
    main()
