"""纯文本 L2 全库排序（不借 L1）：两阶段参考物方案。

Pass 1: 每个目录物品 vs 随机参考物 → P(item 胜 ref) 粗排（全并行，23.5k 对/用户）
Pass 2: 粗排 top-500 vs 粗排第一（强参考物）→ 精排顶部
指标：协议 v2（catalog_eval 子集 + top_catalog 掩码 + ranking_metrics 全指标），
对照同子集上的 ItemCF-positive / GraphEns。

    PYTHONPATH=src:scripts:../reco-recall/scripts:../reco_alg-data-mining/startlux_service \\
      python scripts/run_fullcatalog_textl2.py --users 300 \
        --adapter outputs/a100_artifacts/pairwise_gr/adapter
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

PROC = Path("data/processed_goodreads")
OUTP = Path("outputs/profiles_pool")
T0 = time.perf_counter()
INSTRUCTIONS = ("Based on the reader's taste profile, which of these two books would "
                "the reader enjoy more? Choose the one they'd like better.")
RUNS = ["lgcn-d256x2", "lgcn-d128x3", "lgcn-d128x3-s2027", "lgcn-d128x3-s2028",
        "lgcn-d128x3-s2029", "lgcn-d128x3-s2030"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="outputs/a100_artifacts/pairwise_gr/adapter")
    ap.add_argument("--model", default="/data/AI/StartLux-Decision-0.8B")
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--top2", type=int, default=500, help="pass2 精排范围")
    ap.add_argument("--pairs-chunk", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/fullcatalog_textl2_results.json")
    args = ap.parse_args()

    from recommender.goodreads import load_goodreads
    from recommender.ranking import (catalog_eval, interactions, ranking_metrics,
                                     top_catalog)
    from run_goodreads_benchmark import cf_scores, latent_scores

    data = load_goodreads(str(PROC / "goodreads.npz"))
    positive = interactions(data, 4)
    ev = catalog_eval(data, "test", cap=args.users)
    users = ev["users"].astype(np.int64)
    pool = ev["pool"].astype(np.int64)
    P = len(pool)
    print(f"users={len(users)} catalog={P} {time.perf_counter() - T0:.0f}s", flush=True)

    item_prof = json.loads((OUTP / "item_profiles.json").read_text())
    user_prof = json.loads((OUTP / "test_v2_user_profiles.json").read_text())
    meta_title = {}
    for line in (PROC / "book_text.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            meta_title[parts[0]] = parts[1]
    books = (PROC / "books.txt").read_text(encoding="utf-8").split()

    def opt_text(it):
        p = item_prof.get(str(int(it)))
        return p if p else meta_title.get(books[int(it)], books[int(it)])

    from eval_pairwise_goodreads import load_model
    model = load_model(args.adapter, args.model)
    print(f"model loaded {time.perf_counter() - T0:.0f}s", flush=True)

    rng = np.random.default_rng(args.seed)
    # 每用户随机参考物（池内，固定种子）
    refs = pool[rng.integers(0, P, size=len(users))]
    scores = np.zeros((len(users), P), dtype=np.float32)

    # ---- Pass 1：全目录 vs 随机参考物（跨用户全并行）----
    pool_texts = [opt_text(it) for it in pool]
    n_done = 0
    for c0 in range(0, len(users) * P, args.pairs_chunk):
        questions, qmeta = {}, []
        k = 0
        while k < args.pairs_chunk and c0 + k < len(users) * P:
            flat = c0 + k
            pos, j = divmod(flat, P)
            u = int(users[pos])
            flip = bool(rng.integers(0, 2))
            it_text, ref_text = pool_texts[j], opt_text(int(refs[pos]))
            questions[f"q{k}"] = {"type": "choice", "instructions": INSTRUCTIONS,
                                  "criteria": {"A": ref_text if flip else it_text,
                                               "B": it_text if flip else ref_text}}
            qmeta.append((pos, j, flip, u))
            k += 1
        states = [user_prof.get(str(u), "A reader with varied tastes.")
                  for _, _, _, u in qmeta]
        answers, _ = model.decide(states, questions)
        for kk in range(len(qmeta)):
            pos, j, flip, _u = qmeta[kk]
            p = answers[f"q{kk}"]["probabilities"]
            pa, pb = p.get("A", 0.5), p.get("B", 0.5)
            scores[pos, j] = pb if flip else pa
        n_done += len(qmeta)
        if (c0 // args.pairs_chunk) % 500 == 0:
            print(f"  pass1 {n_done}/{len(users) * P} {time.perf_counter() - T0:.0f}s",
                  flush=True)
    print(f"pass1 done {time.perf_counter() - T0:.0f}s", flush=True)

    # ---- Pass 2：粗排 top-N vs 粗排第一（强参考物）----
    top1 = pool[np.argsort(-scores, axis=1)[:, 0]]
    for pos in range(len(users)):
        srt = np.argsort(-scores[pos], kind="stable")[: args.top2]
        ref2_text = opt_text(int(top1[pos]))
        state = user_prof.get(str(int(users[pos])), "A reader with varied tastes.")
        questions, metas = {}, []
        qi = 0
        for j in srt:
            it = int(pool[j])
            if it == int(top1[pos]):
                continue
            flip = bool(rng.integers(0, 2))
            it_text = opt_text(it)
            questions[f"q{qi}"] = {"type": "choice", "instructions": INSTRUCTIONS,
                                   "criteria": {"A": ref2_text if flip else it_text,
                                                "B": it_text if flip else ref2_text}}
            metas.append((j, flip))
            qi += 1
        for c0 in range(0, len(metas), args.pairs_chunk):
            qs = {f"q{k}": questions[f"q{c0 + k}"]
                  for k in range(min(args.pairs_chunk, len(metas) - c0))}
            answers, _ = model.decide(state, qs)
            for k in range(len(qs)):
                j, flip = metas[c0 + k]
                p = answers[f"q{k}"]["probabilities"]
                pa, pb = p.get("A", 0.5), p.get("B", 0.5)
                scores[pos, j] = (pb if flip else pa) + 2.0  # 精排层整体抬升，保证在 top-N 内有序
        if pos % 50 == 0:
            print(f"  pass2 {pos}/{len(users)} {time.perf_counter() - T0:.0f}s", flush=True)

    # ---- 指标（协议 v2 原函数）----
    # scores 按 pool 位置索引 → 展开到 item ID 空间供 top_catalog 使用
    from recommender.goodreads import n_items
    ni = n_items(data)
    scores_full = np.full((len(users), ni), -np.inf, dtype=np.float32)
    scores_full[:, pool] = scores
    np.savez_compressed(args.out.replace(".json", "_scores.npz"),
                        scores=scores, users=users, pool=pool)
    top = top_catalog(scores_full, ev, k=200)
    m, pu = ranking_metrics(top, ev)
    # 对照：同子集 ItemCF / GraphEns
    cf = cf_scores(positive, positive, users, args.device)
    if not isinstance(cf, np.ndarray):
        cf = cf.cpu().numpy()
    m_cf, _ = ranking_metrics(top_catalog(cf, ev, k=200), ev)
    zruns = {n: np.load(f"outputs/graph_runs/{n}/factors.npz") for n in RUNS}
    ens = np.zeros_like(cf)
    for n in RUNS:
        s = latent_scores(zruns[n]["users"], zruns[n]["items"], users, args.device)
        if not isinstance(s, np.ndarray):
            s = s.cpu().numpy()
        s = (s - s.mean(axis=1, keepdims=True)) / np.maximum(s.std(axis=1, keepdims=True), 1e-8)
        ens += s.astype(np.float32)
    ens /= len(RUNS)
    m_ens, _ = ranking_metrics(top_catalog(ens, ev, k=200), ev)

    result = {"users": len(users), "adapter": args.adapter,
              "textl2_fullcatalog": m, "itemcf": m_cf, "graphens": m_ens}
    print(json.dumps({k: {kk: round(vv, 5) for kk, vv in v.items() if kk != "users"}
                      for k, v in result.items() if k != "users"},
                     ensure_ascii=False, indent=2), flush=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"saved {args.out} {time.perf_counter() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
