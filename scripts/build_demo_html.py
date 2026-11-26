"""把 demo_data.json 套进模板，生成单文件 HTML。

不依赖网络和 Python 环境，双击就能开，现场展示不怕环境出问题。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>推荐对比 Demo</title>
<style>
:root { color-scheme: light }
* { box-sizing: border-box }
body {
  margin: 0; background: #f7f4ee; color: #1c1a18;
  font-family: "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
  line-height: 1.6;
}
header { padding: 28px 32px 18px; border-bottom: 1px solid #ddd6c9 }
h1 { margin: 0 0 6px; font-size: 24px; font-weight: 600; letter-spacing: .5px }
.sub { color: #6d6558; font-size: 14px }
.wrap { display: flex; gap: 0; align-items: stretch; min-height: calc(100vh - 92px) }
aside { width: 168px; border-right: 1px solid #ddd6c9; padding: 18px 14px; flex-shrink: 0 }
aside .label { font-size: 12px; color: #8a8272; margin-bottom: 10px; letter-spacing: 1px }
.case-btn {
  display: block; width: 100%; text-align: left; margin-bottom: 6px;
  padding: 8px 10px; border: 1px solid transparent; background: transparent;
  font: inherit; font-size: 14px; color: #3a352e; cursor: pointer; border-radius: 3px;
}
.case-btn:hover { background: #efeade }
.case-btn.on { background: #fff; border-color: #c9c0ae; font-weight: 600 }
main { flex: 1; padding: 24px 32px 40px; overflow-y: auto }
.profile { display: flex; gap: 28px; flex-wrap: wrap; margin-bottom: 22px }
.profile > div { flex: 1; min-width: 280px }
.profile h3 { margin: 0 0 8px; font-size: 13px; font-weight: 600; color: #6d6558; letter-spacing: 1px }
.chips { display: flex; flex-wrap: wrap; gap: 6px }
.chip { padding: 3px 10px; border-radius: 999px; font-size: 13px; border: 1px solid #d5cbb8; background: #fff }
.chip.bad { border-color: #d9a99c; background: #fdf1ee; color: #8d3626 }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 22px }
@media (max-width: 900px) { .cols { grid-template-columns: 1fr } }
.col { background: #fff; border: 1px solid #ddd6c9; border-radius: 4px; overflow: hidden }
.col-head { padding: 12px 16px; border-bottom: 1px solid #e9e3d7; font-size: 14px }
.col-head b { font-weight: 600 }
.col-head span { color: #7d7466; font-size: 12px; margin-left: 6px }
ol { margin: 0; padding: 6px 0; list-style: none }
li { display: flex; gap: 10px; padding: 7px 16px; font-size: 14px; align-items: baseline }
li .no { color: #a49a88; font-size: 12px; width: 16px; flex-shrink: 0; font-variant-numeric: tabular-nums }
li .name { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap }
li.hit { background: #fdf1ee }
li.hit .name { color: #8d3626 }
.tag { font-size: 11px; color: #8d3626; border: 1px solid #e2b6a8; padding: 0 5px; border-radius: 2px; flex-shrink: 0 }
.note { margin-top: 20px; padding: 14px 16px; border-left: 3px solid #b3432f; background: #fbf7ef; font-size: 14px; color: #4a443a }
.note b { color: #8d3626 }
.foot { margin-top: 16px; font-size: 12px; color: #8a8272 }
</style>
</head>
<body>
<header>
  <h1>左栏只看你喜欢的，右栏还知道你讨厌什么</h1>
  <div class="sub" id="proto"></div>
</header>
<div class="wrap">
  <aside><div class="label">选择用户</div><div id="cases"></div></aside>
  <main>
    <div class="profile">
      <div><h3>他给过 4–5 星的</h3><div class="chips" id="liked"></div></div>
      <div><h3>他给过 1–2 星的</h3><div class="chips" id="disliked"></div></div>
    </div>
    <div class="cols">
      <div class="col">
        <div class="col-head"><b>只看喜欢</b><span>ItemCF · 不区分喜恶</span></div>
        <ol id="left"></ol>
      </div>
      <div class="col">
        <div class="col-head"><b>减去讨厌</b><span>正负画像 · α=0.5</span></div>
        <ol id="right"></ol>
      </div>
    </div>
    <div class="note" id="note"></div>
    <div class="foot" id="foot"></div>
  </main>
</div>
<script>
const DATA = __DATA__;
const palette = (list, bad) => list.map(t => `<span class="chip${bad ? ' bad' : ''}">${esc(t)}</span>`).join('');
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const isAsin = t => /^B0[A-Z0-9]{8}$/.test(t) || /^B1[A-Z0-9]{8}$/.test(t);

function render(i) {
  const c = DATA.cases[i];
  document.getElementById('liked').innerHTML = palette(c.liked, false);
  document.getElementById('disliked').innerHTML = palette(c.disliked, true);
  const list = (el, items) => {
    document.getElementById(el).innerHTML = items.map((x, k) => {
      const name = isAsin(x.title) ? '（该条目在元数据中无标题）' : x.title;
      return `<li class="${x.disliked ? 'hit' : ''}"><span class="no">${k+1}</span>
        <span class="name">${esc(name)}</span>
        ${x.disliked ? '<span class="tag">你打过 1–2 星</span>' : ''}</li>`;
    }).join('');
  };
  list('left', c.left);
  list('right', c.right);
  const dropped = c.dropped.filter(d => !isAsin(d.title)).map(d => '《' + d.title + '》');
  document.getElementById('note').innerHTML = c.left_neg_hits > 0
    ? `只看喜欢时，前十里有 <b>${c.left_neg_hits}</b> 部是他明确打过 1–2 星的；加上负反馈后降到 <b>${c.right_neg_hits}</b> 部。` +
      (dropped.length ? ` 被挤掉的是 ${dropped.slice(0, 3).join('、')}。` : '')
    : `这个用户的负反馈没有进入前十，两栏结果一致。`;
  document.querySelectorAll('.case-btn').forEach((b, k) => b.classList.toggle('on', k === i));
}

document.getElementById('proto').textContent = DATA.protocol;
document.getElementById('cases').innerHTML = DATA.cases
  .map((c, i) => `<button class="case-btn" onclick="render(${i})">${esc(c.id)}</button>`).join('');
document.getElementById('foot').textContent = [DATA.note, DATA.settling].filter(Boolean).join('  ·  ');
render(0);
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="demo/demo_data.json")
    parser.add_argument("--out", default="demo/index.html")
    args = parser.parse_args()
    payload = json.loads(Path(args.data).read_text(encoding="utf-8"))
    html = TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    Path(args.out).write_text(html, encoding="utf-8")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
