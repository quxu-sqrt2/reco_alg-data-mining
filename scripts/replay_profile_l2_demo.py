"""Replay PR #3's embedded profiles and comparison schedule on the local LoRA."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def pr3_rounds(n):
    """修正版 Batcher 奇偶归并调度（补回 base case 比较；PR #4 审查发现旧版缺 71 对）。

    旧版缺陷：merge 的 hi-lo == 2*step 分支为空，位置 0 永不参与，n=30 时
    10 轮 107 对（正确为 15 轮 178 对，0-1 原则验证不通过）。"""
    size = 1 << (n - 1).bit_length()
    last, rounds = [0] * size, []

    def add(i, j):
        depth = max(last[i], last[j]) + 1
        while len(rounds) < depth:
            rounds.append([])
        rounds[depth - 1].append((i, j))
        last[i] = last[j] = depth

    def merge(lo, hi, step):
        if hi - lo > 2 * step:
            merge(lo, hi, 2 * step)
            merge(lo + step, hi, 2 * step)
            for i in range(lo + step, hi - step, 2 * step):
                add(i, i + step)
        else:
            add(lo, lo + step)

    def sort(lo, hi):
        if hi - lo > 1:
            mid = (lo + hi) // 2
            sort(lo, mid)
            sort(mid, hi)
            merge(lo, hi, 1)

    sort(0, size)
    return [row for r in rounds if (row := [(i, j) for i, j in r if j < n])]


def metrics(case, perm):
    candidates = case["l2"]["candidates"]
    top = [candidates[i] for i in perm[:10]]
    discounts = 1 / np.log2(np.arange(2, 12))
    n_pos = case["l2"]["n_pos"]
    return {"ndcg@10": float(sum(d * b["relevant"] for d, b in zip(discounts, top))
                              / discounts[:min(n_pos, 10)].sum()),
            "recall@10": float(sum(b["relevant"] for b in top) / n_pos),
            "observed-low-hit@10": float(sum(b["low"] for b in top) / 10)}


def replay(model, cases, seed, batch_size, progress=None):
    rng = np.random.default_rng(seed)
    ranked = [list(range(len(c["l2"]["candidates"]))) for c in cases]
    trace, snapshots = [], {}
    schedule = pr3_rounds(len(ranked[0]))
    for depth, pairs in enumerate(schedule, 1):
        requests, meta = [], []
        for ci, case in enumerate(cases):
            state = case["l2"]["user_profile"]
            for i, j in pairs:
                a, b = ranked[ci][i], ranked[ci][j]
                flip = bool(rng.integers(0, 2))
                if flip:
                    a, b = b, a
                candidates = case["l2"]["candidates"]
                requests.append((state, candidates[a]["profile"], candidates[b]["profile"]))
                meta.append((ci, i, j, a, b, flip))
        probs = model.probabilities(requests, batch_size)
        for (ci, i, j, a, b, flip), p in zip(meta, probs):
            swap = p > .5 if flip else p < .5
            if swap:
                ranked[ci][i], ranked[ci][j] = ranked[ci][j], ranked[ci][i]
            trace.append({"round": depth, "case": ci, "a_index": a, "b_index": b,
                          "flip": flip, "p_a": float(p), "swapped": bool(swap)})
        snapshots[str(depth)] = copy.deepcopy(ranked)
        if progress:
            progress(depth, len(requests), ranked)
    return {"snapshots": snapshots, "trace": trace}


def profile_tiers():
    """The saved profile page has only these replay snapshots, independent of live tiers."""
    return [{"rounds": r, "label": f"{r} 轮截断", "note": "修正版网络，本机缓存"}
            for r in (3, 4, 10)]


def build_demo(payload, result, target):
    page = Path("demo_goodreads/catalog.html").read_text(encoding="utf-8")
    page = page.replace("if(name.startsWith('__l2_'))return null;", "if(name.startsWith('__l2_')){const r=DATA.l2.table_rows.find(x=>x.label.includes(name.slice(5)+' 轮'));return r?r['ndcg@10']:null;}")
    demo = copy.deepcopy(payload)
    demo["replay_provenance"] = result["provenance"]
    demo["models"] = list(dict.fromkeys(demo["models"]))
    demo["full_test_results"] = demo["results"]
    demo["results"] = {n: {k: float(np.mean([c["metrics"][n][k] for c in demo["cases"]]))
                              for k in ("ndcg@10", "recall@10", "observed-low-hit@10")}
                       for n in demo["models"]}
    demo["users"] = len(demo["cases"])
    demo["default_right"] = "GraphEns"
    demo["l2"]["tiers"] = profile_tiers()
    demo["l2"]["table_rows"] = [
        {"label": f"GraphEns + L2 · {r} 轮（同一组 12 个展示案例）",
         "ndcg@10": result["summary"][str(r)]["ndcg@10"]} for r in (3, 4, 10)]
    demo["l2"]["note"] = "本机实测缓存：PR #3 原始画像、GraphEns top-30、原比较流程。所有顶部数字均为这 12 个案例的均值。"
    for ci, case in enumerate(demo["cases"]):
        case["l2"]["replay"] = {str(r): result["snapshots"][str(r)][ci] for r in (3, 4, 10)}
    # Keep PR #3's existing page; show completed local inference when Run is clicked.
    needle = "st.perm=c.l2.candidates.map((_,i)=>i);st.done=0;"
    assert page.count(needle) == 1
    page = page.replace(needle, needle + "\nconst cached=c.l2.replay?.[String(rounds)];if(cached){st.perm=[...cached];st.done=rounds;renderL2List(c);$('l2-status').textContent='本机实测完成：原画像 / 原候选 / '+rounds+' 轮；展示缓存结果';return;}")
    page = page.replace("▶ 运行 ${rounds} 轮在线重排", "查看 ${rounds} 轮本机结果")
    page = page.replace("在线 L2 重排", "原画像 L2 · 本机实测")
    page = page.replace("GraphEns + L2 在线 · ", "GraphEns + L2 原画像 · ")
    page = page.replace("（实时，已跑 ", "（本机实测，已跑 ")
    page = page.replace("side==='left'?'ItemCF-positive'", "side==='left'?'GraphEns'")
    page = page.replace("if(!c._l2)c._l2={perm:c.l2.candidates.map((_,i)=>i),done:0}",
                        "if(!c._l2)c._l2={perm:[...c.l2.replay['4']],done:4}")
    needle = "$('l2-run').addEventListener('click',runL2);"
    page = page.replace(needle, "$('right-model').value='__l2_4';$('l2-base').parentElement.hidden=true;$('l2-key').parentElement.hidden=true;$('l2-test').hidden=true;" + needle)
    page = page.replace("完整实验表", "本次 12 个案例对比")
    page = page.replace("NDCG@10 相对提升", "案例 NDCG@10 相对变化")
    page = page.replace("左侧总体 NDCG@10", "左侧案例均值 NDCG@10")
    page = page.replace("右侧总体 NDCG@10", "右侧案例均值 NDCG@10")
    page = page.replace("面向完整可推荐书库：图集成 L1 粗排 + 在线 L2 两两决策精排（右侧选档位实时运行），评价用户全部测试期高分书。",
                        "使用 PR #3 原始画像与 GraphEns top-30，在本机重跑 12 个案例；可查看 3、4、10 轮的实测结果。")
    start = page.index("$('context').textContent=`")
    end = page.index("`;", start) + 2
    page = page[:start] + "$('context').textContent='本页所有比较均为 PR #3 固定的 12 个展示案例，不代表全量测试结果。使用内嵌的用户画像、图书画像、GraphEns top-30 和修正版 15 轮 / 178 对完整网络（当前档位为截断）；A/B 摆放以种子 2026 固定。';" + page[end:]
    import re
    page = re.sub(r"\$\('case-sampling'\)\.textContent=`[^`]*`;",
                  "$('case-sampling').textContent='案例沿用 PR #3：原先按 ItemCF 与 Graph-hybrid 对比选取，每类最多 4 人；分类不表示 L2 的改善或变差。';", page)
    page, count = re.subn(r"const DATA=.*?;\s*(?=const \$)",
                         lambda _: "const DATA=" + json.dumps(demo, ensure_ascii=False).replace("</", "<\\/") + ";\n",
                         page, flags=re.S)
    assert count == 1
    target.write_text(page, encoding="utf-8")
    target.with_suffix(".json").write_text(json.dumps(demo, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="demo_goodreads/catalog.json")
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    cases = payload["cases"]
    for c in cases:
        assert c["l2"]["user_profile"]
        assert len(c["l2"]["candidates"]) == 30
        assert len({b["id"] for b in c["l2"]["candidates"]}) == 30
        assert all(b["profile"] for b in c["l2"]["candidates"])
        for k, v in metrics(c, list(range(30))).items():
            np.testing.assert_allclose(v, c["metrics"]["GraphEns"][k])
    out = Path("outputs/profile_l2_demo")
    out.mkdir(parents=True, exist_ok=True)
    from download_goodreads_weights import sha256
    provenance = {"input_sha256": sha256(Path(args.input)), "seed": args.seed,
                  "adapter_sha256": sha256(Path(args.adapter) / "adapter_model.safetensors"),
                  "base_sha256": sha256(Path(args.base) / "model-00001-of-00001.safetensors"),
                  "instructions": payload["l2"]["instructions"],
                  "scope": "12 fixed PR #3 v2 cases; not full-test evaluation",
                  "source_pr_commit": "32376e9f4f03e9456e870f8948794afa0dd423a9",
                  "schedule": "fixed Batcher: 15 rounds, 178 comparisons/user; seeded random A/B, strict swap"}
    digest = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    cache = out / "inference.json"
    if args.reuse:
        result = json.loads(cache.read_text(encoding="utf-8"))
        assert result["input_sha256"] == digest
    else:
        from goodreads_l2_inference import PairwiseL2
        model = PairwiseL2(args.base, args.adapter, instructions=provenance["instructions"])
        start = time.perf_counter()

        def progress(depth, count, ranked):
            value = np.mean([metrics(c, row)["ndcg@10"] for c, row in zip(cases, ranked)])
            print(f"Round {depth}/15: {count} comparisons, NDCG@10={value:.6f}, {time.perf_counter()-start:.0f}s", flush=True)

        result = replay(model, cases, args.seed, args.batch_size, progress)
        result.update(input_sha256=digest, provenance=provenance)
        cache.write_text(json.dumps(result, indent=2), encoding="utf-8")
    rows = {"0": [list(range(30)) for _ in cases], **result["snapshots"]}
    result["summary"] = {}
    for depth in (0, 3, 4, 10):
        personal = [metrics(c, row) for c, row in zip(cases, rows[str(depth)])]
        result["summary"][str(depth)] = {k: float(np.mean([m[k] for m in personal])) for k in personal[0]}
    baseline = result["summary"]["0"]["ndcg@10"]
    for depth in (3, 4, 10):
        result["summary"][str(depth)]["relative_ndcg_change_pct"] = 100 * (result["summary"][str(depth)]["ndcg@10"] / baseline - 1)
    cache.write_text(json.dumps(result, indent=2), encoding="utf-8")
    Path("docs/profile_l2_demo_results.json").write_text(json.dumps({"provenance": provenance, "summary": result["summary"]}, indent=2), encoding="utf-8")
    build_demo(payload, result, Path("demo_goodreads/catalog_profile.html"))
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
