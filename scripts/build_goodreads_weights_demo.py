"""Build an offline, switchable demo from the downloaded graph weights' results."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recommender.goodreads import load_goodreads
from build_goodreads_demo import load_titles


def build_payload(root, processed, protocol="1"):
    report = json.loads((root / "results.json").read_text(encoding="utf-8"))
    with np.load(root / "recommendations.npz") as f:
        recommendations = {key: f[key] for key in f.files}
    with np.load(root / "per_user.npz") as f:
        metrics = {key: f[key] for key in f.files}
    np.testing.assert_array_equal(metrics["users"], recommendations["users"])
    names = list(report["results"])
    reference = "GraphEns-hybrid" if protocol == "1" else "Graph-hybrid"
    delta = metrics[reference + "__ndcg@10"] - metrics["ItemCF-positive__ndcg@10"]
    chosen, population = [], {}
    rng = np.random.default_rng(2026)
    for kind, mask in (("改善", delta > 1e-12), ("变差", delta < -1e-12), ("持平", abs(delta) <= 1e-12)):
        indices = np.flatnonzero(mask)
        population[kind] = int(len(indices))
        chosen.extend((kind, int(i)) for i in np.sort(rng.choice(indices, min(4, len(indices)), replace=False)))
    titles = load_titles(str(processed / "book_titles.json"), str(processed / "books.txt"))
    data = load_goodreads(processed / "goodreads.npz")
    selected_users = {int(metrics["users"][i]) for _, i in chosen}
    histories, high, low = {}, {}, {}
    tr = data["train"]
    for u in selected_users:
        rows = np.flatnonzero(tr["user"] == u)
        rows = rows[np.argsort(-tr["timestamp"][rows])]
        histories[u] = {"liked": [titles.get(int(tr["item"][i]), f"书 #{tr['item'][i]}") for i in rows if tr["rating"][i] >= 4][:5],
                        "disliked": [titles.get(int(tr["item"][i]), f"书 #{tr['item'][i]}") for i in rows if tr["rating"][i] <= 2][:4]}
        target = data["test"]
        high[u] = set(target["item"][(target["user"] == u) & (target["rating"] >= 4)].tolist())
        low[u] = set(target["item"][(target["user"] == u) & (target["rating"] <= 2)].tolist())
    wanted = {int(book) for _, i in chosen for name in names for book in recommendations[name][i, :10] if book >= 0}
    evidence = {}
    with (processed / "reviews_train.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["b"] in wanted and row["b"] not in evidence:
                evidence[row["b"]] = row["text"][:260]
            if len(evidence) == len(wanted):
                break
    cases = []
    for kind, i in chosen:
        u = int(metrics["users"][i])
        books, personal = {}, {}
        for name in names:
            books[name] = [{"id": int(book), "title": titles.get(int(book), f"书 #{book}"),
                            "relevant": int(book) in high[u], "low": int(book) in low[u],
                            "evidence": evidence.get(int(book), "")} for book in recommendations[name][i, :10] if book >= 0]
            personal[name] = {key: float(metrics[name + "__" + key][i]) for key in ("ndcg@10", "recall@10", "observed-low-hit@10")}
        cases.append({"name": f"案例 {len(cases) + 1}", "kind": kind, "user_id": u, "source_index": i, "history": histories[u],
                      "books": books, "metrics": personal})
    info = report["protocol"] if protocol == "2" else report
    return {"models": names, "results": report["results"], "users": info["users"],
            "protocol_id": protocol, "default_right": reference,
            "pool": info["catalog"] if protocol == "2" else info["pool_size"],
            "ensemble": report["selection"].get("ensemble_runs", []),
            "cases": cases, "population": population, "protocol": report["protocol"],
            "sampling": report.get("provenance", {}).get("sampling"),
            "candidate_count_range": report.get("candidate_count_range")}


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>书与你 · 图推荐实验室</title><style>
:root{font-family:"Microsoft YaHei",system-ui,sans-serif;color:#18243b;background:#eef2f8;font-size:16px;color-scheme:light}*{box-sizing:border-box}body{margin:0}header{background:#162b4b;color:white;padding:30px 5vw}h1{font-size:30px;margin:5px 0 10px}header p{color:#cbd7eb;margin:0;max-width:1000px}.eyebrow{font-size:14px;letter-spacing:2px;color:#9ac7ff}.container{max-width:1480px;margin:auto;padding:24px 4vw 40px}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:22px}.stat,.panel{background:white;border:1px solid #dce3ee;border-radius:12px}.stat{padding:18px}.stat span{font-size:14px;color:#53647d}.stat strong{display:block;font-size:28px;margin:6px 0 0;font-variant-numeric:tabular-nums}.workspace{display:grid;grid-template-columns:230px 1fr;gap:20px}.side{padding:18px;height:fit-content}.side h2{font-size:17px;margin-top:0}.case{width:100%;text-align:left;padding:10px;margin:3px 0;border:1px solid transparent;border-radius:7px;background:#f3f6fa;font:inherit;cursor:pointer}.case.active{border-color:#3775c7;background:#eaf2ff}.case span{float:right;font-size:14px;color:#65768d}.history{padding:18px;margin-bottom:16px;display:grid;grid-template-columns:1fr 1fr;gap:20px}.history h3{font-size:15px;margin:0 0 10px}.chips{display:flex;gap:6px;flex-wrap:wrap}.chip{font-size:14px;padding:5px 9px;border:1px solid #dbe3ef;border-radius:6px;background:#f4f7fc}.chip.low{background:#fff1ef;color:#9b3329;border-color:#f2cdc7}.compare{display:grid;grid-template-columns:1fr 1fr;gap:16px}.column{overflow:hidden}.column-head{padding:18px;border-bottom:1px solid #e1e7f0}.column-head label{display:block;font-size:14px;color:#53647d;margin-bottom:8px}.column-head select{font:inherit;width:100%;padding:10px 34px 10px 10px;border:1px solid #c5d1e2;border-radius:6px;background:#fff;appearance:none;background-image:linear-gradient(45deg,transparent 50%,#53647d 50%),linear-gradient(135deg,#53647d 50%,transparent 50%);background-position:calc(100% - 18px) 19px,calc(100% - 13px) 19px;background-size:5px 5px;background-repeat:no-repeat}.local-score{font-size:14px;color:#53647d;margin-top:10px}.books{list-style:none;margin:0;padding:6px 0}.book{padding:12px 18px;border-bottom:1px solid #eef1f6;display:grid;grid-template-columns:24px 1fr;gap:8px}.rank{color:#8290a5;font-size:14px}.title{line-height:1.5;overflow-wrap:anywhere}.tag{display:inline-block;font-size:13px;padding:2px 6px;margin:4px 6px 0 0;border-radius:4px;background:#e5f5ed;color:#196447}.tag.low{background:#ffe9e5;color:#9d352a}.book.hit{background:#f2fbf6}.book.bad{background:#fff5f2}.book details{font-size:14px;color:#61718a;margin-top:7px}.book summary{cursor:pointer}.quote{padding:8px 0;line-height:1.6;color:#485c77}.note{font-size:14px;color:#53647d;line-height:1.8;margin-top:18px}.method{padding:18px;margin-top:20px}.method summary{cursor:pointer;font-weight:600}.method table{border-collapse:collapse;font-size:14px;width:100%;margin:12px 0;white-space:nowrap}.method th,.method td{text-align:left;padding:8px;border-bottom:1px solid #e6ebf3}.table-wrap{overflow-x:auto}.mini{font-size:14px;color:#53647d}.empty{font-size:14px;color:#6a7890}.legend{font-size:14px;margin:0 0 12px;color:#53647d}@media(max-width:850px){.workspace{grid-template-columns:1fr}.side #cases{display:flex;overflow-x:auto;gap:8px}.case{min-width:150px}.stats{grid-template-columns:1fr 1fr}.compare,.history{grid-template-columns:1fr}h1{font-size:26px}.container{padding:18px}header{padding:24px 18px}.method{overflow:hidden}}
.workspace{grid-template-columns:230px minmax(0,1fr)}.workspace>*,.compare>*,.method{min-width:0}.compare{grid-template-columns:repeat(2,minmax(0,1fr))}select{max-width:100%}@media(max-width:850px){.workspace,.compare{grid-template-columns:minmax(0,1fr)}}
.page-tabs{display:flex;gap:10px;margin-bottom:22px}.page-tabs a{color:#d3e2f8;text-decoration:none;border:1px solid #516581;padding:8px 15px;border-radius:7px;font-size:15px}.page-tabs a.active{color:#142a48;background:#fff;border-color:#fff;font-weight:600}.hero{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:25px;align-items:center}.hero-result{text-align:right;padding-left:30px;border-left:1px solid #516581}.hero-result span{display:block;font-size:15px;color:#cbd7eb}.hero-result strong{display:block;color:#89e4bc;font-size:72px;line-height:1.25;font-variant-numeric:tabular-nums;letter-spacing:-3px}.hero-result small{font-size:15px;color:#d3e2f8}.hero p{max-width:750px}@media(max-width:850px){.hero{grid-template-columns:minmax(0,1fr)}.hero-result{text-align:left;padding-left:0;border-left:0}.hero-result strong{font-size:58px}.page-tabs a{padding:8px 12px}}
</style></head><body><header><nav class="page-tabs" aria-label="选择实验协议"><a id="page-one" href="weights.html">一代 · 抽样推荐</a><a id="page-two" href="catalog.html">二代 · 全库推荐</a></nav><div class="hero"><div><div class="eyebrow" id="edition"></div><h1>书与你 · 图推荐实验室</h1><p id="intro"></p></div><div class="hero-result"><span>NDCG@10 相对提升</span><strong id="gain"></strong><small id="hero-comparison"></small></div></div></header>
<div class="container"><div class="stats"><div class="stat"><span>本轮测试用户</span><strong id="users"></strong></div><div class="stat"><span>左侧总体 NDCG@10</span><strong id="left-stat"></strong></div><div class="stat"><span>右侧总体 NDCG@10</span><strong id="right-stat"></strong></div><div class="stat"><span>每位用户的候选范围</span><strong id="scope"></strong></div></div>
<div class="workspace"><aside class="panel side"><h2>选择读者案例</h2><div id="cases"></div><p class="mini" id="case-sampling"></p></aside><main><section class="panel history"><div><h3>训练历史 · 喜欢的书</h3><div class="chips" id="likes"></div></div><div><h3>训练历史 · 不喜欢的书</h3><div class="chips" id="dislikes"></div></div></section>
<p class="legend">绿色：测试期高评分命中　红色：测试期低评分命中　未标记：喜好未知</p><div class="compare"><section class="panel column"><div class="column-head"><label for="left-model">左侧对照算法</label><select id="left-model"></select><div id="left-local" class="local-score"></div></div><ol id="left-books" class="books"></ol></section><section class="panel column"><div class="column-head"><label for="right-model">右侧推荐算法</label><select id="right-model"></select><div id="right-local" class="local-score"></div></div><ol id="right-books" class="books"></ol></section></div>
<p class="note" id="context"></p></main></div>
<details class="panel method"><summary>完整实验表</summary><p class="mini" id="source"></p><div class="table-wrap"><table><thead><tr><th>方法</th><th>NDCG@10</th><th>Recall@10</th><th>已观察低分命中</th></tr></thead><tbody id="results"></tbody></table></div></details>
</div><script>
const DATA=__DATA__;
const $=id=>document.getElementById(id);
const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const label=n=>({'ItemCF-positive':'ItemCF · 高分协同','ItemCF-all':'ItemCF · 全交互','GraphEns':'GraphEns · 六模型集成','GraphEns-hybrid':'GraphEns · 协同与属性融合','GraphEns-lowpen':'GraphEns · 低分惩罚','Graph-hybrid':'Graph-Hybrid · 图与协同融合','Graph-hybrid-no-aspect':'Graph-Hybrid · 去属性对照','Graph-aspect':'图模型 + 评论属性','Shared-B':'共享物品表示','Shared-fusion':'共享表示 + 低分与属性','Popularity':'热门推荐'}[n]||n);
let current=0;
for(const side of ['left','right']){const s=$(side+'-model');s.innerHTML=DATA.models.map(n=>`<option value="${esc(n)}">${esc(label(n))}</option>`).join('');s.value=side==='left'?'ItemCF-positive':DATA.default_right;s.addEventListener('change',render);}
$('users').textContent=DATA.users.toLocaleString();
const sampled=DATA.protocol_id==='1';
$('page-'+(sampled?'one':'two')).classList.add('active');
$('edition').textContent=sampled?'第一代实验 · 抽样候选':'第二代实验 · 全库排序';
document.title=$('edition').textContent+' · 书与你';
$('intro').textContent=sampled?'从基础协同到图集成与属性融合，在同一组候选书中，让喜欢的书排得更靠前。':'面向完整可推荐书库，比较基础协同与图推荐融合，评价用户全部测试期高分书。';
$('scope').textContent=sampled?DATA.candidate_count_range.join('–')+' 本':DATA.pool.toLocaleString()+' 本';
$('case-sampling').textContent=`按 ItemCF 与${label(DATA.default_right)}的对比，每类随机展示最多 4 人。`;
$('cases').innerHTML=DATA.cases.map((c,i)=>`<button class="case" data-case="${i}">${esc(c.name)} <span>${esc(c.kind)}</span></button>`).join('');
document.querySelectorAll('[data-case]').forEach(b=>b.addEventListener('click',()=>{current=Number(b.dataset.case);render();}));
$('source').textContent=sampled?`一代：${DATA.sampling.n_neg} 本随机未读书 + 1 本高分目标书 + 至多 ${DATA.sampling.max_low_per_user} 本同期低分书，抽样书池 ${DATA.pool.toLocaleString()} 本。`:`二代：${DATA.pool.toLocaleString()} 本训练期图书中排序，先排除已读，评价全部测试期高分书。`;
$('results').innerHTML=DATA.models.map(n=>{const m=DATA.results[n];return `<tr><td>${esc(label(n))}</td><td>${m['ndcg@10'].toFixed(5)}</td><td>${m['recall@10'].toFixed(5)}</td><td>${(m['observed-low-hit@10']*100).toFixed(2)}%</td></tr>`;}).join('');
function render(){const c=DATA.cases[current];for(const [id,key] of [['likes','liked'],['dislikes','disliked']]){$(id).innerHTML=c.history[key].length?c.history[key].map(t=>`<span class="chip ${key==='disliked'?'low':''}">${esc(t)}</span>`).join(''):'<span class="empty">无该类训练记录</span>';}
const chosen={};for(const side of ['left','right']){const name=$(side+'-model').value;chosen[side]=name;const m=c.metrics[name];$(side+'-stat').textContent=DATA.results[name]['ndcg@10'].toFixed(5);$(side+'-local').textContent=`本案例 NDCG@10 ${m['ndcg@10'].toFixed(3)} · 前十已知低分 ${c.books[name].filter(b=>b.low).length} 本`;
$(side+'-books').innerHTML=c.books[name].map((b,i)=>`<li class="book ${b.low?'bad':b.relevant?'hit':''}"><span class="rank">${i+1}</span><div><div class="title">${esc(b.title)}</div>${b.relevant?'<span class="tag">测试期 4–5 星</span>':''}${b.low?'<span class="tag low">测试期 1–2 星</span>':''}${b.evidence?`<details><summary>训练期书评参考</summary><div class="quote">${esc(b.evidence)}</div></details>`:''}</div></li>`).join('');}
const a=DATA.results[chosen.left]['ndcg@10'],b=DATA.results[chosen.right]['ndcg@10'];$('gain').textContent=a?((b/a-1)*100>=0?'+':'')+((b/a-1)*100).toFixed(2)+'%':'—';
$('hero-comparison').textContent=`${a.toFixed(5)} → ${b.toFixed(5)}`;
$('context').textContent=`顶部数字来自全体 ${DATA.users.toLocaleString()} 位测试用户，卡片下方是当前案例。原始对比用户分布：改善 ${DATA.population['改善']} 人、变差 ${DATA.population['变差']} 人、持平 ${DATA.population['持平']} 人；案例按固定种子随机抽取。低分命中只衡量有记录的低分，不代表全部推荐的真实踩雷率。`;
document.querySelectorAll('[data-case]').forEach(b=>b.classList.toggle('active',Number(b.dataset.case)===current));}
render();
</script></body></html>'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=("1", "2"), default="1")
    ap.add_argument("--results")
    ap.add_argument("--processed", default="data/processed_goodreads")
    ap.add_argument("--out")
    args = ap.parse_args()
    root = args.results or ("outputs/benchmark_v1_graph_six" if args.protocol == "1" else "outputs/benchmark_v2")
    payload = build_payload(Path(root), Path(args.processed), args.protocol)
    target = Path(args.out or ("demo_goodreads/weights.html" if args.protocol == "1" else "demo_goodreads/catalog.html"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    encoded = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    if target.exists():
        html, count = re.subn(r"const DATA=.*?;\s*(?=const \$)", lambda _: "const DATA=" + encoded + ";\n",
                             target.read_text(encoding="utf-8"), flags=re.S)
        if count != 1:
            raise ValueError("Existing demo has no unique DATA block")
    else:
        html = TEMPLATE.replace("__DATA__", encoded)
    target.write_text(html, encoding="utf-8")
    print(f"Built {target}: {len(payload['cases'])} cases, {len(payload['models'])} methods", flush=True)


if __name__ == "__main__":
    main()
