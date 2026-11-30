"""Build the A1 English poster with the teammate's full-width architecture panel."""
from __future__ import annotations

import base64
import html
import textwrap
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf"
ASSETS = OUT / "poster_assets"
ARCHITECTURE_SVG = ROOT / "docs" / "figures" / "goodreads_architecture_js.svg"
W, H = 2385, 1684
FONT = "'Arial','Noto Sans SC','Microsoft YaHei',sans-serif"
NAVY, INK, MUTED = "#16324B", "#1D2935", "#5B6D79"
TEAL, CORAL, GOLD, BLUE = "#078779", "#E65B48", "#E7A629", "#3B6FA0"
WHITE, BG, LINE = "#FFFFFF", "#F2F6F7", "#D4E0E4"
MINT, PEACH, SUN, SKY = "#E6F4F1", "#FCECE8", "#FFF4D8", "#E9F1F8"


def tx(x, y, s, z=22, c=INK, w=400, a="start"):
    return f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{z}" font-weight="{w}" fill="{c}" text-anchor="{a}">{html.escape(str(s))}</text>'


def rect(x, y, w, h, fill=WHITE, stroke=LINE, sw=1.5, rx=10):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def ln(x1, y1, x2, y2, c=LINE, sw=2, dash=None):
    dashed = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{sw}"{dashed}/>'


def wrap(x, y, s, width, z=19, lh=25, c=MUTED, w=400):
    rows = textwrap.wrap(s, width=width, break_long_words=False)
    return "".join(tx(x, y + i * lh, row, z, c, w) for i, row in enumerate(rows))


def text_lines(x, y, rows, z=19, lh=25, c=MUTED, w=400):
    """Render deliberately broken lines without splitting semantic units."""
    return "".join(tx(x, y + i * lh, row, z, c, w) for i, row in enumerate(rows))


def head(x, y, s, c=TEAL, z=27):
    return tx(x, y, s, z, c, 900) + ln(x, y + 10, x + 86, y + 10, c, 5)


def book(x, y, c, mark):
    return (rect(x, y, 50, 66, WHITE, c, 2.5, 5) + ln(x + 11, y + 10, x + 11, y + 54, c, 2)
            + f'<circle cx="{x+38}" cy="{y+51}" r="11" fill="{c}"/>'
            + tx(x + 38, y + 57, mark, 13, WHITE, 800, "middle"))


def embedded_path(x, y, w, h, path, preserve="xMidYMid meet"):
    mime = "image/svg+xml" if path.suffix.lower() == ".svg" else "image/png"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="data:{mime};base64,{payload}" preserveAspectRatio="{preserve}"/>'


def embedded_asset(x, y, w, h, name, preserve="xMidYMid meet"):
    return embedded_path(x, y, w, h, ASSETS / name, preserve)


def prepare_sjtu_logo() -> Path:
    """Recolor the official transparent SJTU web logo for a white print header."""
    source = ASSETS / "sjtu_logo_white.png"
    target = ASSETS / "sjtu_logo_red.png"
    ASSETS.mkdir(parents=True, exist_ok=True)
    image = Image.open(source).convert("RGBA")
    alpha = image.getchannel("A")
    logo = Image.new("RGBA", image.size, (183, 18, 52, 0))
    logo.putalpha(alpha)
    logo = logo.resize((image.width * 4, image.height * 4), Image.Resampling.LANCZOS)
    logo.save(target, optimize=True)
    return target


def build() -> str:
    logo = prepare_sjtu_logo()
    if not ARCHITECTURE_SVG.exists():
        raise FileNotFoundError(f"Missing architecture SVG: {ARCHITECTURE_SVG}")
    o = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="841mm" height="594mm" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        f'<rect width="{W}" height="160" fill="{WHITE}"/>',
        f'<rect width="{W}" height="9" fill="{NAVY}"/><rect y="153" width="{W}" height="7" fill="{TEAL}"/>',
        embedded_path(42, 38, 285, 83, logo),
        tx(1200, 50, "BEYOND THE LIKE", 37, NAVY, 900, "middle"),
        tx(1200, 84, "Graph Recommendation with Negative Feedback and Review-Aware Reranking", 24, INK, 700, "middle"),
        tx(1200, 118, "Quxu Peng  ·  Yidan Lin  ·  Xin Luo", 18, MUTED, 600, "middle"),
        tx(1200, 142, "Shanghai Jiao Tong University", 14, MUTED, 500, "middle"),
        tx(2335, 55, "AI3602 Data Mining", 21, NAVY, 800, "end"),
        tx(2335, 85, "GROUP 1", 18, TEAL, 800, "end"),
        tx(2335, 112, "A1 POSTER · 2026", 14, MUTED, 600, "end"),
        rect(35, 180, 2315, 800, WHITE, LINE, 1.8, 12),
        embedded_path(45, 190, 2295, 780, ARCHITECTURE_SVG),
    ]

    # Bottom row follows the teammate poster's horizontal composition while retaining
    # the original poster's scenario, strategy, guardrails and explanatory wording.
    left_x, left_w = 35, 520
    mid_x, mid_w = 575, 900
    right_x, right_w = 1495, 855
    panel_y, panel_h = 1000, 645
    o += [rect(left_x, panel_y, left_w, panel_h), rect(mid_x, panel_y, mid_w, panel_h),
          rect(right_x, panel_y, right_w, panel_h),
          head(left_x + 24, 1042, "EXAMPLE", CORAL), head(mid_x + 24, 1042, "EVALUATION & RESULTS", TEAL),
          head(right_x + 24, 1042, "EVIDENCE & GUARDRAILS", CORAL)]

    # Compact copy leaves room for larger print typography.
    o += [
        text_lines(left_x + 24, 1082, [
            "A reader's 4-5 star history defines what to retrieve;",
            "1-2 star ratings define what to avoid.",
            "We rank 23,551 books, mask seen items, and return",
            "an evidence-backed Top-10.",
        ], 19, 25),
        rect(left_x + 22, 1190, left_w - 44, 155, SUN, GOLD, 1.6, 8),
        tx(left_x + 40, 1220, "Observed case", 20, GOLD, 800),
        text_lines(left_x + 40, 1247, [
            "ItemCF missed every held-out positive.",
            "Graph-hybrid ranked a future 4-5 star book at #9.",
            "Aggregate results appear at right.",
        ], 17, 22),
        tx(left_x + 24, 1380, "TECHNICAL STRATEGY", 23, TEAL, 900), ln(left_x + 24, 1390, left_x + 110, 1390, TEAL, 5),
    ]
    strategies = [
        ("1", "Temporal full-catalog protocol",
         ["• Chronological split", "• Train-only learning", "• Seen-item masking"], BLUE),
        ("2", "Graph-collaborative fusion",
         ["• LightGCN graph signal", "• Standardized ItemCF", "• Seven review aspects"], TEAL),
        ("3", "Review-aware pairwise ranking",
         ["• Top-30 reranking", "• 15 Batcher rounds", "• 178 comparisons per user"], GOLD),
    ]
    for i, (n, title, body_lines, color) in enumerate(strategies):
        yy = 1408 + i * 80
        o += [f'<circle cx="{left_x+42}" cy="{yy}" r="15" fill="{color}"/>',
              tx(left_x + 42, yy + 6, n, 14, WHITE, 800, "middle"),
              tx(left_x + 70, yy - 1, title, 19, color, 800),
              text_lines(left_x + 70, yy + 24, body_lines, 15, 18, MUTED, 450)]

    # Current formal evaluation: trajectory plus metric-level movement.
    o += [embedded_asset(mid_x + 12, 1060, mid_w - 24, 268, "l2_rounds_en.svg"),
          embedded_asset(mid_x + 12, 1320, mid_w - 24, 305, "l2_metrics_en.svg")]

    # Current statistical evidence and the unchanged metric/protocol definitions.
    o += [embedded_asset(right_x + 14, 1060, right_w - 28, 228, "l2_effects_en.svg"),
          rect(right_x + 22, 1292, right_w - 44, 96, MINT, TEAL, 1.7, 8),
           tx(right_x + 42, 1321, "What the evidence supports", 22, TEAL, 800),
          text_lines(right_x + 42, 1348, [
              "Graph-hybrid L2: ΔNDCG@10=+0.00361; its 95% CI excludes zero.",
              "GraphEns reaches 0.03801, but its CI includes zero.",
          ], 16, 21),
          rect(right_x + 22, 1400, 510, 130, SKY, BLUE, 1.7, 8),
           tx(right_x + 42, 1430, "Evaluation guardrails", 21, BLUE, 800),
          text_lines(right_x + 42, 1458, [
              "Full-catalog ranking for 6,000 users",
              "Seen items masked before Top-K",
              "Paired bootstrap with 2,000 resamples",
          ], 16, 21),
          rect(right_x + 548, 1400, right_w - 570, 130, PEACH, CORAL, 1.7, 8),
           tx(right_x + 568, 1430, "Scope boundary", 20, CORAL, 800),
          text_lines(right_x + 568, 1458, [
              "Offline validation only",
              "Known low-hit covers",
              "observed future 1-2 star ratings",
          ], 16, 21),
          rect(right_x + 22, 1542, right_w - 44, 82, WHITE, BLUE, 1.7, 8),
           tx(right_x + 42, 1571, "Metric contract", 20, BLUE, 800),
          text_lines(right_x + 42, 1598, [
              "NDCG: ranking  |  Recall: retrieval",
              "Low-hit: observed negatives ↓  |  Coverage: breadth",
          ], 16, 19),
          tx(45, 1668, "AI3602 Data Mining · Full-catalog Goodreads protocol · A1 landscape", 11, MUTED, 500),
          tx(2340, 1668, "Current formal results: 15 rounds · 178 comparisons · 6,000 users", 11, MUTED, 500, "end"),
          "</svg>"]
    return "".join(o)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    svg = build()
    stem = "ai3602_goodreads_poster_en_a1_team_layout"
    (OUT / f"{stem}.svg").write_text(svg, encoding="utf-8")
    (OUT / "poster_en_a1_team_layout_print.html").write_text(
        '<!doctype html><meta charset="utf-8"><style>@page{size:841mm 594mm;margin:0}'
        'html,body{margin:0;width:100%;height:100%;overflow:hidden}svg{width:100%;height:100%;display:block}</style>' + svg,
        encoding="utf-8",
    )
    print("built", OUT / f"{stem}.svg")


if __name__ == "__main__":
    main()
