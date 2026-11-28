"""生成方法流程 SVG：三类信号 → 一次重排 → 两种协议的结果。"""

from __future__ import annotations

import argparse
from pathlib import Path

W, H = 1600, 980
BG = "#f7f4ee"
INK = "#1c1a18"
MUTED = "#6d6558"
BORDER = "#d5cbb8"
ACCENT = "#b3432f"
GREEN = "#3f5a2a"
PAPER = "#fffdf8"

FONT = "Noto Sans CJK SC, Source Han Sans SC, sans-serif"


def esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=15, fill=INK, weight="normal", anchor="start", spacing=0, opacity=1.0):
    return (f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}" letter-spacing="{spacing}" '
            f'opacity="{opacity}">{esc(s)}</text>')


def box(x, y, w, h, fill=PAPER, stroke=BORDER, rx=6, dash=None, sw=1.2):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def arrow(x1, y1, x2, y2, color=MUTED, width=1.4, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{width}"{d} marker-end="url(#head)"/>')


def build() -> str:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '<marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{MUTED}"/>',
        "</marker>",
        "</defs>",
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
    ]

    # 标题
    parts.append(text(60, 62, "方法流程", 30, INK, "600", spacing=1))
    parts.append(text(60, 88, "三类信号先各自成向量，再落进同一次重排", 15, MUTED))

    # --- 数据 ---
    parts.append(box(60, 120, 300, 300))
    parts.append(text(84, 152, "数据", 17, ACCENT, "600"))
    parts.append(text(84, 184, "Goodreads 子集", 16))
    parts.append(text(84, 212, "124 万条评分", 14, MUTED))
    parts.append(text(84, 236, "18,868 用户 · 25,469 本书", 14, MUTED))
    parts.append(f'<line x1="84" y1="258" x2="336" y2="258" stroke="{BORDER}"/>')
    parts.append(text(84, 284, "按时间切分", 14))
    parts.append(text(84, 308, "训练 80% · 验证 10% · 测试 10%", 13, MUTED))
    parts.append(text(84, 334, "候选池 12,399 本", 13, MUTED))
    parts.append(f'<line x1="84" y1="356" x2="336" y2="356" stroke="{BORDER}"/>')
    parts.append(text(84, 382, "评分语义", 14))
    parts.append(text(84, 406, "4–5 星 喜欢 · 1–2 星 讨厌", 13, MUTED))

    # --- 三类信号 ---
    rows = [
        (120, "交互记录", "读过哪些书", "B(u,i) = Σ 相似度(i, j)，j ∈ 喜欢的书", "所有方法的基础分"),
        (300, "低分历史", "明确不喜欢哪些书", "D(u,i) = 平均相似度(i, j)，j ∈ 讨厌的书", "只往下压，不往上抬"),
        (480, "历史评论", "在意哪些方面", "A(u,i) = Σ w(u,a) · q(i,a)，七类属性", "评论抽取 + 图书口碑"),
    ]
    for y, title, sub, formula, note in rows:
        parts.append(box(400, y, 480, 140))
        parts.append(text(424, y + 34, title, 17, INK, "600"))
        parts.append(text(424, y + 58, sub, 13, MUTED))
        parts.append(text(424, y + 92, formula, 14, INK))
        parts.append(text(424, y + 118, note, 12, MUTED))

    # 数据 → 三类信号
    for cy in (190, 370, 550):
        parts.append(arrow(360, cy, 392, cy))

    # --- 融合 ---
    parts.append(box(940, 250, 250, 240, fill="#fbf7ef", stroke=ACCENT))
    parts.append(text(1065, 288, "融合打分", 16, ACCENT, "600", anchor="middle"))
    parts.append(text(1065, 330, "S(u,i) =", 18, INK, anchor="middle"))
    parts.append(text(1065, 362, "norm(B)", 17, GREEN, "600", anchor="middle"))
    parts.append(text(1065, 392, "− α · norm(D)", 17, ACCENT, "600", anchor="middle"))
    parts.append(text(1065, 422, "+ β · A", 17, INK, "600", anchor="middle"))
    parts.append(f'<line x1="970" y1="440" x2="1160" y2="440" stroke="{BORDER}"/>')
    parts.append(text(1065, 464, "α、β 在验证集选", 12, MUTED, anchor="middle"))

    for cy, ty in ((190, 300), (370, 370), (550, 440)):
        parts.append(arrow(884, cy, 932, ty))

    # --- 输出 ---
    parts.append(box(1240, 120, 300, 180))
    parts.append(text(1264, 152, "输出", 17, ACCENT, "600"))
    parts.append(text(1264, 184, "重排后的 Top-10", 15))
    parts.append(text(1264, 210, "每本附属性匹配分与评论依据", 12, MUTED))
    parts.append(text(1264, 246, "Demo：10 个案例，改善 5 / 变差 3 / 持平 2", 12, MUTED))
    parts.append(arrow(1198, 300, 1232, 240))

    # --- 评测 ---
    parts.append(box(1240, 330, 300, 330))
    parts.append(text(1264, 362, "两种评测协议", 17, ACCENT, "600"))

    parts.append(text(1264, 396, "① 99 个随机候选", 14, INK, "600"))
    parts.append(text(1264, 420, "协同 0.2975 → 完整 0.3039", 13, MUTED))
    parts.append(text(1264, 442, "踩雷 2.76% → 2.40%", 13, MUTED))
    parts.append(text(1264, 464, "属性 +0.56，t = 4.17", 13, GREEN))

    parts.append(f'<line x1="1264" y1="484" x2="1516" y2="484" stroke="{BORDER}"/>')

    parts.append(text(1264, 514, "② 真实召回候选", 14, INK, "600"))
    parts.append(text(1264, 538, "协同 0.0130 → 完整 0.0127", 13, MUTED))
    parts.append(text(1264, 560, "增益消失，t = −0.66", 13, ACCENT), )
    parts.append(text(1264, 592, "候选 = 协同 top-500 ∪ 文本 top-500", 11, MUTED))
    parts.append(text(1264, 612, "平均每用户 830 本", 11, MUTED))

    parts.append(arrow(1198, 370, 1232, 360))

    # --- 结论条 ---
    parts.append(box(60, 660, 1480, 150, fill="#fbf7ef", stroke=ACCENT, dash="6 4"))
    parts.append(text(84, 696, "结论", 17, ACCENT, "600"))
    parts.append(text(84, 730, "两类信号改善的是「从大量无关候选里挑出相关的」，不是「在强候选之间排序」。", 17, INK))
    parts.append(text(84, 762, "因此结论必须带候选集条件：召回差时有用，召回好时无效。", 15, MUTED))
    parts.append(f'<line x1="985" y1="690" x2="985" y2="786" stroke="{BORDER}"/>')
    parts.append(text(1012, 706, "4,000 个测试用户，按右栏相对左栏的变化", 12, MUTED))
    parts.append(text(1012, 744, "622", 30, GREEN, "600"))
    parts.append(text(1012, 768, "改善", 12, MUTED))
    parts.append(text(1122, 744, "1,732", 30, MUTED, "600"))
    parts.append(text(1122, 768, "持平", 12, MUTED))
    parts.append(text(1246, 744, "398", 30, ACCENT, "600"))
    parts.append(text(1246, 768, "变差", 12, MUTED))

    # --- 底部：五个陷阱 ---
    parts.append(text(60, 866, "过程中被证伪的五种「提升」", 14, MUTED, "600"))
    traps = ["并列排序", "候选集含训练负反馈", "评论泄漏", "全量排序口径", "候选集构造"]
    x = 60
    for t in traps:
        w = 22 + len(t) * 15
        parts.append(box(x, 884, w, 38, fill=PAPER, stroke=BORDER, rx=19))
        parts.append(text(x + w / 2, 909, t, 13, MUTED, anchor="middle"))
        x += w + 12

    parts.append(text(60, 952, "每种都用对照组复核过：换协议后增益消失，或随机对照得到同样幅度。", 13, MUTED))

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures/logic.svg")
    ap.add_argument("--png", default="docs/figures/logic.png")
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(build(), encoding="utf-8")
    print(f"written: {args.out}")
    try:
        import cairosvg
        cairosvg.svg2png(url=args.out, write_to=args.png, scale=1.4, background_color=BG)
        print(f"written: {args.png}")
    except Exception as exc:  # pragma: no cover
        print(f"PNG 渲染失败：{exc}")


if __name__ == "__main__":
    main()
