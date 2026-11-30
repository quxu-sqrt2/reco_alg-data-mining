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


def load_titles(path, books_file):
    """与 build_goodreads_demo.load_titles 相同（内联以避免 sklearn 依赖链）。"""
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    books = Path(books_file).read_text(encoding="utf-8").split()
    return {i: raw.get(bid, f"书 #{bid}") for i, bid in enumerate(books)}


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
<p class="legend">绿色：测试期高评分命中　红色：测试期低评分命中　未标记：喜好未知</p><section class="panel" id="l2-panel" style="display:none;padding:14px 18px;margin-bottom:16px"><div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center"><b>在线 L2 重排</b><label class="mini">API <input id="l2-base" size="26" placeholder="默认本机 http://127.0.0.1:18090"></label><label class="mini">Key <input id="l2-key" size="12" type="password"></label><button id="l2-test" class="case" style="width:auto;padding:6px 12px">测试连接</button><button id="l2-run" class="case" style="width:auto;padding:6px 12px">▶ 运行</button><span id="l2-status" class="mini"></span></div><div class="mini" id="l2-note" style="margin-top:6px"></div></section><div class="compare"><section class="panel column"><div class="column-head"><label for="left-model">左侧对照算法</label><select id="left-model"></select><div id="left-local" class="local-score"></div></div><ol id="left-books" class="books"></ol></section><section class="panel column"><div class="column-head"><label for="right-model">右侧推荐算法</label><select id="right-model"></select><div id="right-local" class="local-score"></div></div><ol id="right-books" class="books"></ol></section></div>
<p class="note" id="context"></p></main></div>
<details class="panel method"><summary>完整实验表</summary><p class="mini" id="source"></p><div class="table-wrap"><table><thead><tr><th>方法</th><th>NDCG@10</th><th>Recall@10</th><th>已观察低分命中</th></tr></thead><tbody id="results"></tbody></table></div></details>
</div><script>
const DATA=__DATA__;
const $=id=>document.getElementById(id);
const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const label=n=>({'ItemCF-positive':'ItemCF · 高分协同','ItemCF-all':'ItemCF · 全交互','GraphEns':'GraphEns · 六模型集成','GraphEns-hybrid':'GraphEns · 协同与属性融合','GraphEns-lowpen':'GraphEns · 低分惩罚','Graph-hybrid':'Graph-Hybrid · 图与协同融合','Graph-hybrid-no-aspect':'Graph-Hybrid · 去属性对照','Graph-aspect':'图模型 + 评论属性','Shared-B':'共享物品表示','Shared-fusion':'共享表示 + 低分与属性','Popularity':'热门推荐'}[n]||n);
let current=0;
for(const side of ['left','right']){const s=$(side+'-model');s.innerHTML=DATA.models.map(n=>`<option value="${esc(n)}">${esc(label(n))}</option>`).join('');s.value=side==='left'?'ItemCF-positive':DATA.default_right;s.addEventListener('change',render);}
if(DATA.l2){const s=$('right-model');DATA.l2.tiers.forEach(t=>{const o=document.createElement('option');o.value='__l2_'+t.rounds;o.textContent='GraphEns + L2 在线 · '+t.label+'（'+t.note+'）';s.appendChild(o);});
$('l2-base').value=localStorage.getItem('l2_base')||DATA.l2.base_url||('http://'+(location.hostname||'127.0.0.1')+':18090');$('l2-key').value=localStorage.getItem('l2_key')||DATA.l2.api_key;$('l2-note').textContent=DATA.l2.note;
$('l2-run').addEventListener('click',runL2);$('l2-test').addEventListener('click',testL2);}
function batcherRounds(n){if(n<=1)return[];const N=2**Math.ceil(Math.log2(n));const last=new Array(N).fill(0);const rounds=[];
function add(i,j){const d=Math.max(last[i],last[j])+1;while(rounds.length<d)rounds.push([]);rounds[d-1].push([i,j]);last[i]=last[j]=d;}
function merge(lo,hi,step){if(hi-lo>2*step){merge(lo,hi,2*step);merge(lo+step,hi,2*step);for(let i=lo+step;i<hi-step;i+=2*step)add(i,i+step);}else add(lo,lo+step);}
function sortseg(lo,hi){if(hi-lo<=1)return;const mid=lo+((hi-lo)>>1);sortseg(lo,mid);sortseg(mid,hi);merge(lo,hi,1);}
sortseg(0,N);return rounds.map(r=>r.filter(p=>p[0]<n&&p[1]<n)).filter(r=>r.length);}
function ndcg10(perm,cand,npos){let dcg=0;for(let k=0;k<10&&k<perm.length;k++){if(cand[perm[k]].relevant)dcg+=1/Math.log2(k+2);}
let idcg=0;for(let k=0;k<Math.min(npos,10);k++)idcg+=1/Math.log2(k+2);return idcg?dcg/idcg:0;}
function l2State(c){if(!c._l2)c._l2={perm:c.l2.candidates.map((_,i)=>i),done:0};return c._l2;}
function globalNdcg(name){if(name.startsWith('__l2_')){const r=DATA.l2.table_rows.find(x=>x.label.includes(name.slice(5)+' 轮'));return r?r['ndcg@10']:null;}
return DATA.results[name]?DATA.results[name]['ndcg@10']:null;}
function renderL2List(c){const st=l2State(c);$('right-books').innerHTML=st.perm.map((idx,i)=>{const b=c.l2.candidates[idx];
return `<li class="book ${b.low?'bad':b.relevant?'hit':''}"><span class="rank">${i+1}</span><div><div class="title">${esc(b.title)}</div>${b.relevant?'<span class="tag">测试期 4–5 星</span>':''}${b.low?'<span class="tag low">测试期 1–2 星</span>':''}</div></li>`;}).join('');
const nd=ndcg10(st.perm,c.l2.candidates,c.l2.n_pos);
$('right-local').textContent=`本案例 NDCG@10 ${nd.toFixed(3)}（实时，已跑 ${st.done} 轮） · 前十已知低分 ${st.perm.slice(0,10).filter(x=>c.l2.candidates[x].low).length} 本`;}
async function testL2(){const base=$('l2-base').value.replace(/\/+$/,''),key=$('l2-key').value;const st=$('l2-status');
if(!base){st.textContent='请填写 API 地址（默认本机 http://127.0.0.1:18090）';return;}
st.textContent='连接中…';
try{const r=await fetch(base+'/health',{headers:{'Authorization':'Bearer '+key}});if(!r.ok)throw new Error('HTTP '+r.status);
const d=await r.json();st.textContent=`在线：${d.model} · 微批 ${d.max_batch} · 平均时延 ${d.avg_latency_ms}ms`;}catch(e){st.textContent='连接失败：'+e.message;}}
async function runL2(){const c=DATA.cases[current];const rounds=parseInt($('right-model').value.slice(5));const st=l2State(c);
st.perm=c.l2.candidates.map((_,i)=>i);st.done=0;
const base=$('l2-base').value.replace(/\/+$/,''),key=$('l2-key').value;
if(!base){$('l2-status').textContent='请填写 API 地址（默认本机 http://127.0.0.1:18090）';return;}
localStorage.setItem('l2_base',base);localStorage.setItem('l2_key',key);
const btn=$('l2-run');btn.disabled=true;const status=$('l2-status');const t0=performance.now();
try{const schedule=batcherRounds(c.l2.candidates.length).slice(0,rounds);let cmp=0;
for(let r=0;r<schedule.length;r++){const pairs=schedule[r];const questions={};const meta=[];
pairs.forEach(([i,j],k)=>{const ia=st.perm[i],ib=st.perm[j];const flip=Math.random()<0.5;
questions['q'+k]={type:'choice',instructions:DATA.l2.instructions,criteria:flip?{A:c.l2.candidates[ib].profile,B:c.l2.candidates[ia].profile}:{A:c.l2.candidates[ia].profile,B:c.l2.candidates[ib].profile}};meta.push([i,j,flip]);});
status.textContent=`第 ${r+1}/${schedule.length} 轮请求中（${pairs.length} 对）…`;
const resp=await fetch(base+'/v1/systemone',{method:'POST',headers:{'Content-Type':'application/json','Authorization':'Bearer '+key},body:JSON.stringify({state:c.l2.user_profile,questions})});
if(!resp.ok)throw new Error('HTTP '+resp.status+' '+(await resp.text()).slice(0,120));
const ans=(await resp.json()).answers;
meta.forEach(([i,j,flip],k)=>{const p=ans['q'+k].probabilities;const pa=p.A??0.5,pb=p.B??0.5;const jBetter=flip?(pa>pb):(pb>pa);
if(jBetter){const t=st.perm[i];st.perm[i]=st.perm[j];st.perm[j]=t;}});
cmp+=pairs.length;st.done=r+1;renderL2List(c);
status.textContent=`第 ${r+1}/${schedule.length} 轮完成，累计 ${cmp} 对，${((performance.now()-t0)/1000).toFixed(1)}s`;}
status.textContent=`完成：${rounds} 轮 ${cmp} 对，共 ${((performance.now()-t0)/1000).toFixed(1)}s（单用户实时）`;}
catch(e){status.textContent='出错：'+e.message+'（检查 API 地址 / 密钥 / 服务在线）';}
finally{btn.disabled=false;}}
$('users').textContent=DATA.users.toLocaleString();
const sampled=DATA.protocol_id==='1';
$('page-'+(sampled?'one':'two')).classList.add('active');
$('edition').textContent=sampled?'第一代实验 · 抽样候选':'第二代实验 · 全库排序';
document.title=$('edition').textContent+' · 书与你';
$('intro').textContent=sampled?'从基础协同到图集成与属性融合，在同一组候选书中，让喜欢的书排得更靠前。':(DATA.l2?'面向完整可推荐书库：图集成 L1 粗排 + 在线 L2 两两决策精排（右侧选档位实时运行），评价用户全部测试期高分书。':'面向完整可推荐书库，比较基础协同与图推荐融合，评价用户全部测试期高分书。');
$('scope').textContent=sampled?DATA.candidate_count_range.join('–')+' 本':DATA.pool.toLocaleString()+' 本';
$('case-sampling').textContent=`按 ItemCF 与${label(DATA.default_right)}的对比，每类随机展示最多 4 人。`;
$('cases').innerHTML=DATA.cases.map((c,i)=>`<button class="case" data-case="${i}">${esc(c.name)} <span>${esc(c.kind)}</span></button>`).join('');
document.querySelectorAll('[data-case]').forEach(b=>b.addEventListener('click',()=>{current=Number(b.dataset.case);render();}));
$('source').textContent=sampled?`一代：${DATA.sampling.n_neg} 本随机未读书 + 1 本高分目标书 + 至多 ${DATA.sampling.max_low_per_user} 本同期低分书，抽样书池 ${DATA.pool.toLocaleString()} 本。`:`二代：${DATA.pool.toLocaleString()} 本训练期图书中排序，先排除已读，评价全部测试期高分书。`;
$('results').innerHTML=DATA.models.map(n=>{const m=DATA.results[n];return `<tr><td>${esc(label(n))}</td><td>${m['ndcg@10'].toFixed(5)}</td><td>${m['recall@10'].toFixed(5)}</td><td>${(m['observed-low-hit@10']*100).toFixed(2)}%</td></tr>`;}).join('')
+(DATA.l2?DATA.l2.table_rows.map(r=>`<tr><td>${esc(r.label)}</td><td>${r['ndcg@10'].toFixed(5)}</td><td>—</td><td>—</td></tr>`).join(''):'');
function render(){const c=DATA.cases[current];for(const [id,key] of [['likes','liked'],['dislikes','disliked']]){$(id).innerHTML=c.history[key].length?c.history[key].map(t=>`<span class="chip ${key==='disliked'?'low':''}">${esc(t)}</span>`).join(''):'<span class="empty">无该类训练记录</span>';}
const chosen={};chosen.left=$('left-model').value;
{const name=chosen.left;const m=c.metrics[name];$('left-stat').textContent=DATA.results[name]['ndcg@10'].toFixed(5);$('left-local').textContent=`本案例 NDCG@10 ${m['ndcg@10'].toFixed(3)} · 前十已知低分 ${c.books[name].filter(b=>b.low).length} 本`;
$('left-books').innerHTML=c.books[name].map((b,i)=>`<li class="book ${b.low?'bad':b.relevant?'hit':''}"><span class="rank">${i+1}</span><div><div class="title">${esc(b.title)}</div>${b.relevant?'<span class="tag">测试期 4–5 星</span>':''}${b.low?'<span class="tag low">测试期 1–2 星</span>':''}${b.evidence?`<details><summary>训练期书评参考</summary><div class="quote">${esc(b.evidence)}</div></details>`:''}</div></li>`).join('');}
{const name=$('right-model').value;chosen.right=name;const panel=$('l2-panel');
if(name.startsWith('__l2_')){const rounds=name.slice(5);panel.style.display='';$('l2-run').textContent=`▶ 运行 ${rounds} 轮在线重排`;
$('right-stat').textContent=(globalNdcg(name)===null?'待重评':globalNdcg(name).toFixed(5));renderL2List(c);}
else{panel.style.display='none';const m=c.metrics[name];$('right-stat').textContent=DATA.results[name]['ndcg@10'].toFixed(5);$('right-local').textContent=`本案例 NDCG@10 ${m['ndcg@10'].toFixed(3)} · 前十已知低分 ${c.books[name].filter(b=>b.low).length} 本`;
$('right-books').innerHTML=c.books[name].map((b,i)=>`<li class="book ${b.low?'bad':b.relevant?'hit':''}"><span class="rank">${i+1}</span><div><div class="title">${esc(b.title)}</div>${b.relevant?'<span class="tag">测试期 4–5 星</span>':''}${b.low?'<span class="tag low">测试期 1–2 星</span>':''}${b.evidence?`<details><summary>训练期书评参考</summary><div class="quote">${esc(b.evidence)}</div></details>`:''}</div></li>`).join('');}}
const a=DATA.results[chosen.left]['ndcg@10'],b=globalNdcg(chosen.right);$('gain').textContent=(a&&b!=null)?((b/a-1)*100>=0?'+':'')+((b/a-1)*100).toFixed(2)+'%':'—';
$('hero-comparison').textContent=`${a.toFixed(5)} → ${b!=null?b.toFixed(5):'—'}`;
$('context').textContent=`顶部数字来自全体 ${DATA.users.toLocaleString()} 位测试用户，卡片下方是当前案例。原始对比用户分布：改善 ${DATA.population['改善']} 人、变差 ${DATA.population['变差']} 人、持平 ${DATA.population['持平']} 人；案例按固定种子随机抽取。低分命中只衡量有记录的低分，不代表全部推荐的真实踩雷率。`;
document.querySelectorAll('[data-case]').forEach(b=>b.classList.toggle('active',Number(b.dataset.case)===current));}
render();
</script></body></html>'''


def render_html(payload):
    return TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))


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
