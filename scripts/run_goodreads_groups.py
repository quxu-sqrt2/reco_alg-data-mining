"""Goodreads 分组分析、权衡曲线与候选 Recall@200。

对应 1127.md 第 8.2 节：区分召回不足与重排问题，并看哪些用户受益。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recommender.aspects import tally  # noqa: E402
from recommender.goodreads import build_eval, load_goodreads, n_items, n_users  # noqa: E402
from recommender.metrics import ndcg_at_k  # noqa: E402
from recommender.models import _minmax  # noqa: E402

from run_goodreads_fusion import load_reviews  # noqa: E402
from run_goodreads_main import SharedPenalty, sum_rows  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed_goodreads/goodreads.npz")
    parser.add_argument("--reviews", default="data/processed_goodreads/reviews_train.jsonl")
    parser.add_argument("--users", type=int, default=6000)
    parser.add_argument("--recall-users", type=int, default=1500)
    parser.add_argument("--tau", type=float, default=3.0)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--beta", type=float, default=0.4)
    parser.add_argument("--out", default="outputs/goodreads_groups.md")
    args = parser.parse_args()

    t0 = time.time()
    data = load_goodreads(args.data)
    user_mentions, book_pos, book_neg, user_item_counts, _ = tally(load_reviews(args.reviews))
    shared = SharedPenalty(data)
    ev = build_eval(data, n_users_cap=args.users, seed=0, min_item_count=20)
    print(f"[{time.time()-t0:.0f}s] 评估集 {len(ev['users'])} 用户", flush=True)

    def aspect_vec(u, cand, test_item):
        own = user_item_counts.get((u, test_item)) or {}
        w = {}
        for a, c in (user_mentions.get(u) or {}).items():
            eff = c - own.get(a, 0)
            if eff > 0:
                w[a] = float(np.log1p(eff))
        total = sum(w.values())
        if not total:
            return np.zeros(len(cand))
        w = {a: v / total for a, v in w.items()}
        out = np.zeros(len(cand))
        for k, x in enumerate(cand.tolist()):
            acc = 0.0
            for a, wa in w.items():
                p, n = book_pos.get(x, {}).get(a, 0), book_neg.get(x, {}).get(a, 0)
                if x == test_item and own:
                    p -= own.get(a, 0)
                if p + n:
                    acc += wa * (p - n) / (p + n + args.tau)
            out[k] = acc
        return out

    # 历史长度与负反馈数量
    tr = data["train"]
    hist = np.bincount(tr["user"], minlength=n_users(data))
    low_cnt = np.bincount(tr["user"][tr["rating"] <= 2], minlength=n_users(data))
    lows_all = {}
    for u, b in zip(tr["user"][tr["rating"] <= 2], tr["item"][tr["rating"] <= 2]):
        lows_all.setdefault(int(u), []).append(int(b))

    records = []
    for pos, u in enumerate(ev["users"]):
        u = int(u)
        cand = ev["items"][ev["indptr"][pos] : ev["indptr"][pos + 1]]
        test_item = int(ev["test_items"][pos])
        neg_len = int(ev["neg_len"][pos])
        lows = set(cand[len(cand) - 1 - neg_len : len(cand) - 1].tolist())
        b = shared.base(u, cand)
        d = shared.penalty(u, cand)
        a = aspect_vec(u, cand, test_item)

        def top10(alpha, beta):
            s = _minmax(b)
            if alpha:
                s = s - alpha * _minmax(d)
            if beta:
                s = s + beta * a
            return cand[np.argsort(-s, kind="stable")[:10]]

        row = {"u": u, "hist": int(hist[u]), "lows": int(low_cnt[u]),
               "y": test_item, "low_set": lows}
        for name, (al, be) in {
            "B": (0.0, 0.0), "B−alphaD": (args.alpha, 0.0),
            "B+betaA": (0.0, args.beta), "B−alphaD+betaA": (args.alpha, args.beta),
        }.items():
            t = top10(al, be)
            row[name] = (ndcg_at_k(t, {test_item}, 10), len(set(t.tolist()) & lows) / 10)
        records.append(row)
    print(f"[{time.time()-t0:.0f}s] 逐用户打分完成", flush=True)

    def agg(rows, name):
        nd = np.array([r[name][0] for r in rows])
        lw = np.array([r[name][1] for r in rows])
        return float(nd.mean()), float(lw.mean()), len(rows)

    groups = {
        "训练历史短（≤20）": [r for r in records if r["hist"] <= 20],
        "训练历史中（21–60）": [r for r in records if 20 < r["hist"] <= 60],
        "训练历史长（>60）": [r for r in records if r["hist"] > 60],
        "无训练低分": [r for r in records if r["lows"] == 0],
        "低分 1–2 条": [r for r in records if 1 <= r["lows"] <= 2],
        "低分 ≥3 条": [r for r in records if r["lows"] >= 3],
    }

    lines = []
    lines.append("| 分组 | 人数 | B NDCG | +属性 NDCG | +负反馈+属性 NDCG | B 踩雷 | 完整 踩雷 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for name, rows in groups.items():
        if not rows:
            continue
        b_nd, b_lw, n = agg(rows, "B")
        a_nd, _, _ = agg(rows, "B+betaA")
        f_nd, f_lw, _ = agg(rows, "B−alphaD+betaA")
        lines.append(f"| {name} | {n} | {b_nd:.4f} | {a_nd:.4f} | {f_nd:.4f} | {b_lw:.4f} | {f_lw:.4f} |")

    # 候选 Recall@200：在整个候选池里按 B 排序，看测试正例能否进前 200
    pool = ev["pool"]
    in_pool = np.zeros(n_items(data), dtype=bool)
    in_pool[pool] = True
    R = shared.by_item[pool]                       # 池内书 × 用户
    recall_users = records[: args.recall_users]
    hits = 0
    recallable = 0
    batch = 300
    for start in range(0, len(recall_users), batch):
        chunk = recall_users[start : start + batch]
        cols = []
        for r in chunk:
            pos_items = shared.pos_items.get(r["u"], [])
            if not pos_items:
                cols.append(None)
                continue
            w = sum_rows(shared.by_item, np.asarray(pos_items))
            cols.append(w)
        keep = [i for i, c in enumerate(cols) if c is not None]
        if not keep:
            continue
        W = csr_matrix(np.vstack([cols[i].toarray() for i in keep]).T)
        scores = (R @ W).toarray()                 # 池内书 × 本批用户
        for j, i in enumerate(keep):
            test_item = chunk[i]["y"]
            if not in_pool[test_item]:
                continue
            recallable += 1
            col = scores[:, j]
            top200 = np.argpartition(-col, 200)[:200]
            if test_item in set(pool[top200].tolist()):
                hits += 1
    print(f"[{time.time()-t0:.0f}s] Recall@200：{recallable} 个可召回用户，命中 {hits} "
          f"({hits/max(recallable,1):.1%})", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("# Goodreads 分组与召回\n\n")
        fh.write(f"测试用户 {len(records)}，τ={args.tau} α={args.alpha} β={args.beta}。\n\n")
        fh.write("\n".join(lines) + "\n")
        fh.write(f"\n候选 Recall@200：{hits/max(recallable,1):.1%}（{recallable} 个可召回用户）\n")
    print("\n".join(lines))
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump({"users": len(records), "groups": {
            name: {"n": len(rows), "B": agg(rows, "B"), "B+A": agg(rows, "B+betaA"),
                   "B+D+A": agg(rows, "B−alphaD+betaA")}
            for name, rows in groups.items() if rows}}, fh, ensure_ascii=False, indent=2)
    print(f"written: {out}（{time.time()-t0:.0f}s）")


if __name__ == "__main__":
    main()
