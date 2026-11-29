"""迁移探针：fthard 模型在重排候选上的真实两两胜率。

val_acc=0.994 是「训练构造的 (target, L1-top50负例) 对」上的准确率；
重排时模型面对的是「test 用户 top-30 内的任意两候选」。本探针直接测后者：
对 200 个 test 用户，取其 L1 top-30 中的每个真阳性，与 5 个随机其他候选
两两比较（与评测完全相同的 decide 输入格式），报告胜率/准确率。

    PYTHONPATH=... python scripts/probe_transfer.py --adapter outputs_a100/pairwise_hard/adapter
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="outputs_a100/pairwise_hard/adapter")
    ap.add_argument("--model", default="model/StartLux-Decision-0.8B")
    ap.add_argument("--users", type=int, default=200)
    ap.add_argument("--n-cmp", type=int, default=5)
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from recommender.goodreads import load_goodreads
    from recommender.ranking import catalog_eval, interactions, top_catalog
    from run_goodreads_benchmark import cf_scores, scaled, latent_scores
    from profiles_common import pool_ids

    data = load_goodreads(str(PROC / "goodreads.npz"))
    positive = interactions(data, 4)
    features = np.load(PROC / "aspect_features.npz")
    quality = (features["pos"] - features["neg"]) / (features["pos"] + features["neg"] + 3)
    sel = json.loads(Path("docs/benchmark_v2_selection.json").read_text())["selection"]
    z = np.load("outputs/graph_runs/lightgcn-s2028/factors.npz")

    ev = catalog_eval(data, "test", cap=6000)
    ev = {**ev, "users": ev["users"][: args.users], "seen": ev["seen"][: args.users],
          "positive": ev["positive"][: args.users], "negative": ev["negative"][: args.users]}
    users = ev["users"]
    device = "cuda"
    cf = cf_scores(positive, positive, users, device)
    cfz = scaled(cf, ev, device)
    graph = scaled(latent_scores(z["users"], z["items"], users, device), ev, device)
    aspect = (features["weights"][users] @ quality.T).astype(np.float32)
    import torch
    aspect = torch.as_tensor(aspect, device=device)
    l1 = graph + sel["Graph-hybrid"]["cf_weight"] * cfz + sel["Graph-hybrid"]["beta"] * aspect
    if not isinstance(l1, np.ndarray):
        l1 = l1.cpu().numpy()
    top200 = top_catalog(l1, ev, k=200)
    print(f"L1 top-200 ready {time.perf_counter() - T0:.0f}s", flush=True)

    meta_title = {}
    for line in (PROC / "book_text.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            meta_title[parts[0]] = parts[1]
    books = (PROC / "books.txt").read_text(encoding="utf-8").split()
    import os as _os
    _sfx = "_v3" if _os.environ.get("PROFILES_V3") else ""
    item_prof = json.loads((OUTP / f"item_profiles{_sfx}.json").read_text())
    user_prof = json.loads((OUTP / f"test_v2_user_profiles{_sfx}.json").read_text())

    def opt_text(it):
        p = item_prof.get(str(int(it)))
        return p if p else meta_title.get(books[int(it)], books[int(it)])

    from eval_pairwise_goodreads import load_model
    model = load_model(args.adapter, args.model)
    print(f"model loaded {time.perf_counter() - T0:.0f}s", flush=True)

    rng = np.random.default_rng(args.seed)
    topk = args.topk
    n_win = n_tot = 0
    win_probs = []
    for pos, u in enumerate(users):
        u = int(u)
        row = top200[pos, :topk]
        valid = row[row >= 0]
        if len(valid) < 2:
            continue
        # 真阳性 = top-30 中属于该用户 test 正例的项
        pr = ev["positive"][pos]
        pos_cols = set(pr.indices.tolist()) if pr.nnz else set()
        targets_in = [int(x) for x in valid if int(x) in pos_cols]
        if not targets_in:
            continue
        state = user_prof.get(str(u), "A reader with varied tastes.")
        for tgt in targets_in:
            others = [int(x) for x in valid if int(x) != tgt]
            picks = rng.choice(len(others), size=min(args.n_cmp, len(others)), replace=False)
            questions = {}
            metas = []
            for qi, pi in enumerate(picks):
                other = others[int(pi)]
                tt, ot = opt_text(tgt), opt_text(other)
                flip = bool(rng.integers(0, 2))
                questions[f"q{qi}"] = {"type": "choice", "instructions": INSTRUCTIONS,
                                       "criteria": {"A": ot if flip else tt,
                                                    "B": tt if flip else ot}}
                metas.append(flip)
            answers, _ = model.decide(state, questions)
            for qi, flip in enumerate(metas):
                p = answers[f"q{qi}"]["probabilities"]
                pa, pb = p.get("A", 0.5), p.get("B", 0.5)
                p_tgt = pb if flip else pa
                win_probs.append(p_tgt)
                n_win += p_tgt > 0.5
                n_tot += 1
        if pos % 50 == 0:
            print(f"  {pos}/{len(users)} win_rate={n_win / max(n_tot, 1):.3f} "
                  f"{time.perf_counter() - T0:.0f}s", flush=True)

    wp = np.array(win_probs)
    print(json.dumps({
        "users": len(users), "comparisons": n_tot,
        "win_rate(p>0.5)": float(n_win / max(n_tot, 1)),
        "mean_p_target": float(wp.mean()),
        "p10/p50/p90": [float(np.quantile(wp, q)) for q in (0.1, 0.5, 0.9)],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
