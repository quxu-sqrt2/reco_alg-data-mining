"""把 demo_data.json 渲染成单文件 HTML（图书版）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>图书推荐对比</title>
<style>
:root { color-scheme: light }
* { box-sizing: border-box }
body { margin: 0; background: #f7f4ee; color: #1c1a18;
  font-family: "PingFang SC", "Microsoft YaHei", system-ui, sans-serif; line-height: 1.6 }
header { padding: 26px 32px 16px; border-bottom: 1px solid #ddd6c9 }
h1 { margin: 0 0 6px; font-size: 23px; font-weight: 600 }
.sub { color: #6d6558; font-size: 13px }
.wrap { display: flex; min-height: calc(100vh - 86px) }
aside { width: 160px; border-right: 1px solid #ddd6c9; padding: 16px 12px; flex-shrink: 0 }
.label { font-size: 12px; color: #8a8272; margin-bottom: 10px; letter-spacing: 1px }
.case-btn { display: block; width: 100%; text-align: left; margin-bottom: 6px; padding: 8px 10px;
  border: 1px solid transparent; background: transparent; font: inherit; font-size: 14px;
  color: #3a352e; cursor: pointer; border-radius: 3px }
.case-btn:hover { background: #efeade }
.case-btn.on { background: #fff; border-color: #c9c0ae; font-weight: 600 }
main { flex: 1; padding: 22px 30px 40px; overflow-y: auto }
.profile { display: flex; gap: 24px; flex-wrap: wrap; margin-bottom: 18px }
.profile > div { flex: 1; min-width: 260px }
h3 { margin: 0 0 8px; font-size: 13px; font-weight: 600; color: #6d6558; letter-spacing: 1px }
.chips { display: flex; flex-wrap: wrap; gap: 6px }
.chip { padding: 3px 10px; border-radius: 999px; font-size: 13px; border: 1px solid #d5cbb8; background: #fff }
.chip.bad { border-color: #d9a99c; background: #fdf1ee; color: #8d3626 }
.chip.w { border-color: #b7c7a8; background: #f2f7ec; color: #3f5a2a }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 20px }
@media (max-width: 900px) { .cols { grid-template-columns: 1fr } }
.col { background: #fff; border: 1px solid #ddd6c9; border-radius: 4px; overflow: hidden }
.col-head { padding: 11px 16px; border-bottom: 1px solid #e9e3d7; font-size: 14px }
.col-head span { color: #7d7466; font-size: 12px; margin-left: 6px }
ol { margin: 0; padding: 6px 0; list-style: none }
li { display: flex; gap: 10px; padding: 7px 16px; font-size: 14px; align-items: baseline }
li .no { color: #a49a88; font-size: 12px; width: 16px; flex-shrink: 0 }
li .name { flex: 1 }
li .sc { color: #8a8272; font-size: 12px; font-variant-numeric: tabular-nums }
li.hit { background: #fdf1ee }
li.hit .name { color: #8d3626 }
.tag { font-size: 11px; color: #8d3626; border: 1px solid #e2b6a8; padding: 0 5px; border-radius: 2px }
.evidence { margin-top: 18px; background: #fff; border: 1px solid #ddd6c9; border-radius: 4px; padding: 14px 16px }
.evidence h3 { margin-bottom: 10px }
.ev { font-size: 13px; color: #4a443a; margin-bottom: 10px; padding-left: 10px; border-left: 2px solid #d9cfba }
.ev b { color: #1c1a18 }
.note { margin-top: 16px; padding: 14px 16px; border-left: 3px solid #b3432f; background: #fbf7ef; font-size: 14px }
.foot { margin-top: 14px; font-size: 12px; color: #8a8272 }
.badge { display: inline-block; padding: 2px 9px; border-radius: 3px; font-size: 12px;
  margin-left: 8px; vertical-align: 2px }
.badge.up { background: #eaf3e2; color: #3f5a2a; border: 1px solid #b7c7a8 }
.badge.down { background: #fdf1ee; color: #8d3626; border: 1px solid #d9a99c }
.badge.flat { background: #f0eee9; color: #6d6558; border: 1px solid #d5cbb8 }
.metrics { display: flex; gap: 26px; margin: 0 0 16px; font-size: 13px; color: #4a443a }
.metrics b { font-variant-numeric: tabular-nums }
</style>
</head>
<body>
<header>
  <h1><span id="headline">基础协同 vs 负反馈 + 属性重排</span> <span class="badge" id="kind"></span></h1>
  <div class="sub" id="proto"></div>
  <div class="sub" id="global"></div>
</header>
<div class="wrap">
  <aside><div class="label">选择用户</div><div id="cases"></div></aside>
  <main>
    <div class="profile">
      <div><h3>读过且评 4–5 星</h3><div class="chips" id="liked"></div></div>
      <div><h3>读过且评 1–2 星</h3><div class="chips" id="disliked"></div></div>
      <div><h3>他在评论里最常提</h3><div class="chips" id="aspects"></div></div>
    </div>
    <div class="metrics" id="metrics"></div>
    <div class="cols">
      <div class="col"><div class="col-head"><b id="left-label">基础协同</b><span id="left-caption">只用相似度</span></div><ol id="left"></ol></div>
      <div class="col"><div class="col-head"><b id="right-label">负反馈 + 属性</b><span id="right-caption">减去讨厌的，按在意的方面排序</span></div><ol id="right"></ol></div>
    </div>
    <div class="evidence"><h3>推荐图书的训练期评论参考</h3><div id="ev"></div></div>
    <div class="note" id="note"></div>
    <div class="foot" id="foot"></div>
  </main>
</div>
<script>
const DATA = __DATA__;
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const chips = (list, cls) => list.map(t => `<span class="chip ${cls}">${esc(t)}</span>`).join('');

function render(i) {
  const c = DATA.cases[i];
  document.getElementById('liked').innerHTML = chips(c.liked, '');
  document.getElementById('disliked').innerHTML = chips(c.disliked, 'bad');
  document.getElementById('aspects').innerHTML = c.aspects.map(a => `<span class="chip w">${esc(a.name)} ${a.w}</span>`).join('');
  const list = (el, items) => {
    document.getElementById(el).innerHTML = items.map((x, k) =>
      `<li class="${x.dislike ? 'hit' : ''}"><span class="no">${k+1}</span>` +
      `<span class="name">${esc(x.title)}${x.dislike ? ' <span class="tag">测试期 1–2 星</span>' : ''}${x.relevant ? ' <span class="chip w">测试期 4–5 星</span>' : ''}</span>` +
      `<span class="sc">${x.aspect > 0 ? '+' : ''}${x.aspect.toFixed(3)}</span></li>`).join('');
  };
  list('left', c.left);
  list('right', c.right);
  const kindEl = document.getElementById('kind');
  kindEl.textContent = c.kind;
  kindEl.className = 'badge ' + ({'改善':'up','变差':'down','持平':'flat'}[c.kind] || 'flat');
  document.getElementById('metrics').innerHTML =
    `NDCG@10 <b>${c.left_ndcg.toFixed(3)} → ${c.right_ndcg.toFixed(3)}</b>` +
    `<span>前十里的踩雷书 <b>${c.left_low} → ${c.right_low}</b></span>` +
    `<span>两栏不同书目数 <b>${c.diff}</b></span>`;
  document.getElementById('ev').innerHTML = c.evidence.map(e =>
    `<div class="ev"><b>${esc(e.title)}</b><br>${esc(e.text)}</div>`).join('');
  document.getElementById('note').innerHTML = c.left_low > 0
    ? `基础协同的前十里有 <b>${c.left_low}</b> 本测试期低分书，右栏剩 <b>${c.right_low}</b> 本；两栏共 <b>${c.diff}</b> 本书仅出现在其中一栏。`
    : `基础协同命中 ${c.left_low} 本测试低分书，右栏命中 ${c.right_low} 本。未观察到评分的书不能据此判为安全。`;
  document.querySelectorAll('.case-btn').forEach((b, k) => b.classList.toggle('on', k === i));
}
document.getElementById('proto').textContent = DATA.protocol;
document.getElementById('global').textContent = DATA.global_summary || '';
for (const [id, key] of [['headline','headline'], ['left-label','left_label'], ['right-label','right_label'], ['left-caption','left_caption'], ['right-caption','right_caption']]) {
  if (DATA[key]) document.getElementById(id).textContent = DATA[key];
}
document.getElementById('cases').innerHTML = DATA.cases.map((c, i) =>
  `<button class="case-btn" onclick="render(${i})">${esc(c.id)}</button>`).join('');
document.getElementById('foot').textContent = DATA.sampling + '  ' + DATA.settling;
render(0);
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="demo_goodreads/demo_data.json")
    ap.add_argument("--out", default="demo_goodreads/index.html")
    args = ap.parse_args()
    payload = json.loads(Path(args.data).read_text(encoding="utf-8"))
    html = TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))
    Path(args.out).write_text(html, encoding="utf-8")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
