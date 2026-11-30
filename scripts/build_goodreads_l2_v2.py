"""协议 v2 下的 L1/L2 重排评测（与 docs/05 表格完全同口径）。

L1 = Graph-hybrid（lightgcn-s2028 + 1×ItemCF + 0.6×aspect，docs/benchmark_v2_selection.json
冻结选择）。L2 = 0.8B 画像两两模型重排 L1 的 top-K，再拼回 top-200 列表，用
ranking_metrics（全部高分正例、已读屏蔽、全库目录）出 NDCG@10/Recall，并做
per-user 配对 bootstrap。L1-only 应复现 0.03353。

    PYTHONPATH=src:scripts:../reco_alg-data-mining/startlux_service \\
      ../reco_alg-data-mining/startlux_service/.venv/bin/python \\
      scripts/build_goodreads_l2_v2.py --users 6000 --topk 30 \
      --adapter outputs/pairwise_gr/adapter_ep0
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

PROC = Path("data/processed_goodreads")
OUTP = Path("outputs/profiles_pool")
T0 = time.perf_counter()
INSTRUCTIONS = ("Based on the reader's taste profile, which of these two books would "
                "the reader enjoy more? Choose the one they'd like better.")
INSTRUCTIONS_RAW = ("Based on the reader's reading history, which of these two books would "
                    "the reader enjoy more? Choose the one they'd like better.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--options-source", choices=["profile", "raw"], default="profile")
    ap.add_argument("--users", type=int, default=6000)
    ap.add_argument("--user-offset", type=int, default=0,
                    help="固定 6000 人样本内的起始位置；用于多分片并行")
    ap.add_argument("--save-shard-data", action="store_true",
                    help="保存逐用户 NDCG 与逐轮 Top10，供 aggregate_l2_shards.py 严格聚合")
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs-chunk", type=int, default=384)
    ap.add_argument("--l2-method", choices=["pairs", "wide"], default="pairs",
                    help="pairs=两两 choice（模型训练格式，默认）；wide=锦标赛（备用）")
    ap.add_argument("--l1-mode", choices=["hybrid", "ensemble"], default="hybrid", help="L1=Graph-hybrid 或 GraphEns 集成")
    ap.add_argument("--l2-sort", choices=["network", "allpairs"], default="network",
                    help="network=Batcher 排序网络（O(K log²K) 对 + 跨用户按轮批量化）")
    ap.add_argument("--reranker", choices=["startlux", "d3"], default="startlux",
                    help="d3=托管决策 API（原生 >26 选项；key 读 reco_alg-data-mining/.env）")
    ap.add_argument("--d3-env", default="../reco_alg-data-mining/.env")
    ap.add_argument("--model", default="/data/AI/StartLux-Decision-0.8B")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from recommender.goodreads import load_goodreads, n_items, n_users
    from recommender.ranking import catalog_eval, ranking_metrics, top_catalog, paired_bootstrap
    from run_goodreads_benchmark import cf_scores, scaled, latent_scores

    data = load_goodreads(str(PROC / "goodreads.npz"))
    from recommender.ranking import interactions
    positive = interactions(data, 4)
    all_inter = interactions(data)
    features = np.load("data/processed_goodreads/aspect_features.npz")
    quality = (features["pos"] - features["neg"]) / (features["pos"] + features["neg"] + 3)
    device = "cuda"

    ev = catalog_eval(data, "test", cap=6000)  # 固定 6000 人样本（嵌套：前缀切片）
    if args.users <= 0 or args.user_offset < 0 or args.user_offset + args.users > len(ev["users"]):
        ap.error(f"invalid user shard: offset={args.user_offset}, users={args.users}")
    ev = {**ev, "users": ev["users"][args.user_offset: args.user_offset + args.users],
          "seen": ev["seen"][args.user_offset: args.user_offset + args.users],
          "positive": ev["positive"][args.user_offset: args.user_offset + args.users],
          "negative": ev["negative"][args.user_offset: args.user_offset + args.users]}
    users = ev["users"]
    print(f"users={len(users)} catalog={len(ev['pool'])} "
          f"positives={ev['positive'].nnz} {time.perf_counter() - T0:.0f}s", flush=True)

    # ---- L1：Graph-hybrid（冻结选择）或 GraphEns（集成均值）----
    sel = json.loads(Path("docs/benchmark_v2_selection.json").read_text())["selection"]
    cf = cf_scores(positive, positive, users, device)
    cfz = scaled(cf, ev, device)
    if args.l1_mode == "ensemble":
        ENS_RUNS = ["lgcn-d256x2", "lgcn-d128x3", "lgcn-d128x3-s2027",
                    "lgcn-d128x3-s2028", "lgcn-d128x3-s2029", "lgcn-d128x3-s2030"]
        graph = sum(scaled(latent_scores(
            np.load(f"outputs/graph_runs/{n}/factors.npz")["users"],
            np.load(f"outputs/graph_runs/{n}/factors.npz")["items"],
            users, device), ev, device) for n in ENS_RUNS) / len(ENS_RUNS)
        l1 = graph  # 集成均值直接做 L1（不再加 ItemCF/属性——图集成已含协同）
        print(f"L1=GraphEns({len(ENS_RUNS)} runs)", flush=True)
    else:
        run_name = sel["graph_run"]
        z = np.load(f"outputs/graph_runs/{run_name}/factors.npz")
        graph = scaled(latent_scores(z["users"], z["items"], users, device), ev, device)
        aspect = (features["weights"][users] @ quality.T).astype(np.float32)
        if device == "cuda":
            import torch
            aspect = torch.as_tensor(aspect, device=device)
        fusion = sel["Graph-hybrid"]
        l1 = graph + fusion["cf_weight"] * cfz + fusion["beta"] * aspect
    if device == "cuda":
        import torch
        l1 = l1.cpu().numpy()
    top200 = top_catalog(l1, ev, k=200)
    l1_summary, l1_per_user = ranking_metrics(top200, ev)
    print(f"L1-only: {json.dumps({k: v for k, v in l1_summary.items() if k != 'coverage@10'})}",
          flush=True)

    # ---- oracle 上界诊断：top-K 内完美重排（正例提前）的最大可得 NDCG@10 ----
    topk_diag = min(args.topk, top200.shape[1])
    safe = np.maximum(top200[:, :topk_diag], 0)
    rows = np.repeat(np.arange(len(top200)), topk_diag)
    hits = np.asarray(ev["positive"][rows, safe.ravel()]).reshape(safe.shape) * (top200[:, :topk_diag] >= 0)
    n_pos_10 = hits[:, :10].sum(axis=1)
    n_pos_top = hits.sum(axis=1)
    total = ev["positive"].getnnz(axis=1)
    discounts = 1 / np.log2(np.arange(2, topk_diag + 2))
    ideal_full = np.cumsum(1 / np.log2(np.arange(2, 21)))
    idx_ideal = np.minimum(total, 10) - 1
    oracle_hits = np.zeros(len(top200))
    for r in range(len(top200)):
        np_pos = int(min(n_pos_top[r], 10))
        if np_pos:
            oracle_hits[r] = discounts[:np_pos].sum()  # 正例置于 rank 1..np_pos
        oracle_hits[r] /= ideal_full[idx_ideal[r]]
    n_pos_mid = n_pos_top - n_pos_10
    print(f"ORACLE@top{topk_diag}: ndcg@10={oracle_hits.mean():.5f} "
          f"(L1={l1_summary['ndcg@10']:.5f}, 上界增益 {oracle_hits.mean() - l1_summary['ndcg@10']:+.5f})；"
          f"平均正例 top10={n_pos_10.mean():.3f} top11..{topk_diag}={n_pos_mid.mean():.3f} "
          f"可提升用户比例={(n_pos_mid > 0).mean():.3f}", flush=True)

    # ---- L2 输入 ----
    meta_title = {}
    for line in (PROC / "book_text.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            meta_title[parts[0]] = parts[1]
    books = (PROC / "books.txt").read_text(encoding="utf-8").split()
    item_prof = user_prof = {}
    n_user_fb = 0
    if args.options_source == "profile":
        item_prof = json.loads((OUTP / "item_profiles.json").read_text())
        user_prof = json.loads((OUTP / "test_v2_user_profiles.json").read_text())
    instr = INSTRUCTIONS if args.options_source == "profile" else INSTRUCTIONS_RAW

    def opt_text(it):
        p = item_prof.get(str(int(it)))
        if p:
            return p
        return meta_title.get(books[int(it)], books[int(it)])

    if args.reranker == "d3":
        env_path = Path(args.d3_env)
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                key = {"JEV_API_KEY": "D3_API_KEY"}.get(k.strip(), k.strip())
                os.environ.setdefault(key, v.strip())
        os.environ.setdefault("D3_BASE_URL", "https://api.moark.com/v1")
        os.environ.setdefault("D3_MODEL", "d3")
        from d3_client import decide as d3_decide, decide_batch as d3_decide_batch
        model = None
        print(f"reranker=d3 base={os.environ.get('D3_BASE_URL')} model={os.environ.get('D3_MODEL')}",
              flush=True)
    elif args.l2_method == "wide":
        from jev_infer import TextDecision
        model = TextDecision(args.model, device="cuda",
                             adapter={"base": args.model,
                                      "adapter": args.adapter} if args.adapter else None)
    else:
        from eval_pairwise_goodreads import load_model
        model = load_model(args.adapter, args.model)
    print(f"model loaded method={args.l2_method} reranker={args.reranker} "
          f"{time.perf_counter() - T0:.0f}s", flush=True)

    if args.options_source == "profile":
        from profiles_common import user_hist
        ptr, items_full, ratings_full = user_hist(data)
    topk = min(args.topk, top200.shape[1])
    new_top = top200.copy()
    round_metrics = []
    round_top10 = []
    schedule = {"type": args.l2_sort}
    for pos, u in enumerate(users):
        row = top200[pos, :topk]
        valid = row[row >= 0]
        if len(valid) < 2:
            continue
        texts = [opt_text(x) for x in valid]
        nc = len(valid)
        if args.options_source == "profile":
            state = user_prof.get(str(int(u)))
            if state is None:
                n_user_fb += 1
                s, e = ptr[int(u)], ptr[int(u) + 1]
                state = f"({e - s} books rated)"
        else:
            s, e = ptr[int(u)], ptr[int(u) + 1]
            lines = [f"The reader has rated {e - s} books."]
            for j in range(max(0, e - 12), e):
                rr = int(min(max(round(float(ratings_full[j])), 1), 5))
                lines.append(f"{'★' * rr}{'☆' * (5 - rr)} "
                             f"{meta_title.get(books[int(items_full[j])], '?')}")
            state = "\n".join(lines)
        pairs = [(i, j) for i in range(nc) for j in range(i + 1, nc)]
        if args.l2_sort == "network":
            continue  # 网络模式在下面跨用户批处理
        if args.reranker == "d3":
            criteria = {f"c{k}": texts[k] for k in range(nc)}
            probs = d3_decide(state, criteria, instr)
            win = np.array([probs.get(f"c{k}", 0.0) for k in range(nc)],
                           dtype=np.float32)
        elif args.l2_method == "wide":
            criteria = {f"c{k}": texts[k] for k in range(nc)}
            probs = model.wide_choice(state, instr, criteria)
            win = np.array([probs.get(f"c{k}", 0.0) for k in range(nc)],
                           dtype=np.float32)
        else:
            questions = {f"q{qi}": {"type": "choice", "instructions": instr,
                                    "criteria": {"A": texts[i], "B": texts[j]}}
                         for qi, (i, j) in enumerate(pairs)}
            win = np.zeros(nc, dtype=np.float32)
            qids = list(questions)
            for c in range(0, len(qids), args.pairs_chunk):
                chunk = {q: questions[q] for q in qids[c: c + args.pairs_chunk]}
                answers, _ = model.decide(state, chunk)
                for q, (i, j) in zip(qids[c: c + args.pairs_chunk],
                                     pairs[c: c + args.pairs_chunk]):
                    p = answers[q]["probabilities"]
                    win[i] += p.get("A", 0.5)
                    win[j] += p.get("B", 0.5)
        order = np.argsort(-win, kind="stable")
        new_top[pos, :len(valid)] = valid[order]

    if args.l2_sort == "network":
        # ---- 共享修正版 Batcher 网络 + 跨用户按轮批量化 ----
        from goodreads_l2_inference import batcher_rounds

        rounds = batcher_rounds(topk)
        n_cmp = sum(len(r) for r in rounds)
        schedule.update(rounds=len(rounds), comparisons_per_user=n_cmp)
        print(f"排序网络: {len(rounds)} 轮 / 每用户 {n_cmp} 对（全配对为 "
              f"{topk * (topk - 1) // 2}），跨用户按轮批量化", flush=True)

        # 预生成每个用户 state 与初始 top-K 排列
        pos_valid = [pos for pos in range(len(users)) if (new_top[pos, :topk] >= 0).all()]
        states = []
        for pos in pos_valid:
            u = int(users[pos])
            if args.options_source == "profile":
                st = user_prof.get(str(u))
                if st is None:
                    s, e = ptr[u], ptr[u + 1]
                    st = f"({e - s} books rated)"
            else:
                s, e = ptr[u], ptr[u + 1]
                lines = [f"The reader has rated {e - s} books."]
                for j in range(max(0, e - 12), e):
                    rr = int(min(max(round(float(ratings_full[j])), 1), 5))
                    lines.append(f"{'★' * rr}{'☆' * (5 - rr)} "
                                 f"{meta_title.get(books[int(items_full[j])], '?')}")
                st = "\n".join(lines)
            states.append(st)
        rngs = {pos: np.random.default_rng(np.random.SeedSequence([args.seed, int(users[pos])]))
                for pos in pos_valid}

        for depth, round_pairs in enumerate(rounds):
            qstates, qtexts, qmeta = [], [], []
            for k, pos in enumerate(pos_valid):
                st = states[k]
                perm_row = new_top[pos, :topk]
                for (i, j) in round_pairs:
                    ia, ib = int(perm_row[i]), int(perm_row[j])
                    ta, tb = opt_text(ia), opt_text(ib)
                    flip = bool(rngs[pos].integers(0, 2))
                    qstates.append(st)
                    if flip:
                        qtexts.append((tb, ta))
                        qmeta.append((pos, i, j, True))
                    else:
                        qtexts.append((ta, tb))
                        qmeta.append((pos, i, j, False))
            probs_all = {}
            if args.reranker == "d3":
                requests = [(f"q{k}", qstates[k],
                             {"A": qtexts[k][0], "B": qtexts[k][1]}, instr)
                            for k in range(len(qstates))]
                probs_all = d3_decide_batch(requests, workers=32)
            else:
                for c in range(0, len(qstates), args.pairs_chunk):
                    questions = {f"q{k2}": {"type": "choice", "instructions": instr,
                                            "criteria": {"A": qtexts[c + k2][0],
                                                         "B": qtexts[c + k2][1]}}
                                 for k2 in range(min(args.pairs_chunk, len(qstates) - c))}
                    answers, _ = model.decide(qstates[c: c + len(questions)], questions)
                    for k2 in range(len(questions)):
                        probs_all[f"q{c + k2}"] = answers[f"q{k2}"]["probabilities"]
            for k in range(len(qmeta)):
                p = probs_all[f"q{k}"]
                pos, i, j, flip = qmeta[k]
                pa, pb = p.get("A", 0.5), p.get("B", 0.5)
                # flip=True 时 A=位置 j 的书；j-item 更偏好（严格）→ 交换到位置 i
                j_better = (pa > pb) if flip else (pb > pa)
                if j_better:
                    row = new_top[pos]
                    row[i], row[j] = row[j], row[i]
            import torch as _tc; _tc.cuda.empty_cache()
            cur, _ = ranking_metrics(new_top, ev)
            round_metrics.append({"round": depth + 1, **cur})
            if args.save_shard_data:
                round_top10.append(new_top[:, :10].tolist())
            print(f"  轮 {depth + 1}/{len(rounds)} l2_ndcg@10={cur['ndcg@10']:.5f} "
                  f"(l1={l1_summary['ndcg@10']:.5f}) {time.perf_counter() - T0:.0f}s",
                  flush=True)

        # ---- 单用户时延探针（独占卡、单批 ~11 对、全部调度轮次）----
        if args.reranker == "d3" and pos_valid:
            st = states[0]
            texts0 = [opt_text(int(new_top[0, k])) for k in range(topk)]
            t_lat = []
            for _round in range(len(rounds)):
                t1 = time.perf_counter()
                d3_decide(st, {"A": texts0[0], "B": texts0[1]}, instr)
                t_lat.append(time.perf_counter() - t1)
            print(f"单用户重排时延估计(d3): {float(np.median(t_lat)) * len(rounds):.2f}s"
                  f"（{len(rounds)} 轮 × {np.median(t_lat) * 1000:.0f}ms/次 API）", flush=True)
        elif pos_valid:
            st = states[0]
            texts0 = [opt_text(int(new_top[0, k])) for k in range(topk)]
            torch.cuda.synchronize()
            t_lat = []
            for _round in range(len(rounds)):
                questions = {f"q{k2}": {"type": "choice", "instructions": instr,
                                        "criteria": {"A": texts0[k2], "B": texts0[(k2 + 1) % topk]}}
                             for k2 in range(min(11, topk))}
                t1 = time.perf_counter()
                model.decide(st, questions)
                torch.cuda.synchronize()
                t_lat.append(time.perf_counter() - t1)
            lat = float(np.median(t_lat)) * len(rounds)
            print(f"单用户重排时延估计: {lat:.2f}s（{len(rounds)} 轮 × "
                  f"{np.median(t_lat) * 1000:.0f}ms/轮，独占卡口径）", flush=True)
        if pos % 200 == 0:
            import torch as _tc; _tc.cuda.empty_cache()
            cur, _ = ranking_metrics(new_top, ev)
            print(f"  {pos}/{len(users)} l2_ndcg@10={cur['ndcg@10']:.5f} "
                  f"(l1={l1_summary['ndcg@10']:.5f}) {time.perf_counter() - T0:.0f}s",
                  flush=True)

    l2_summary, l2_per_user = ranking_metrics(new_top, ev)
    cmp = paired_bootstrap(l2_per_user["ndcg@10"], l1_per_user["ndcg@10"])
    res = {"protocol": "v2", "users": len(users), "topk": topk,
           "options_source": args.options_source, "adapter": args.adapter or "zero-shot",
           "l1_mode": args.l1_mode, "seed": args.seed, "schedule": schedule,
           "user_offset": args.user_offset, "pairs_chunk": args.pairs_chunk,
           "ab_seed_policy": "per-user SeedSequence([seed, user_id])",
           "l1": {k: v for k, v in l1_summary.items()},
           "l2": {k: v for k, v in l2_summary.items()},
           "paired_ndcg@10": cmp, "user_profile_fallbacks": n_user_fb,
           "round_metrics": round_metrics, "selection": sel}
    if args.save_shard_data:
        res.update(user_ids=[int(u) for u in users], catalog_items=len(ev["pool"]),
                   per_user_ndcg={"l1": l1_per_user["ndcg@10"].tolist(),
                                  "l2": l2_per_user["ndcg@10"].tolist()},
                   l1_top10=top200[:, :10].tolist(), l2_top10=new_top[:, :10].tolist(),
                   round_top10=round_top10)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    out = args.out or (f"outputs/gr_l2v2_{args.options_source}_{len(users)}"
                       f"_k{topk}_{args.l1_mode}{'_ft' if args.adapter else '_zs'}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
