"""三种评估协议的统一对照。

A 原协议：候选含训练期负反馈商品（这些商品同时用于建画像）
B 标准协议：候选只含 99 个随机未交互商品 + 测试项
C held-out：候选含 1 个 valid 低分项（从未进入训练/画像）

用法：
    python scripts/run_protocol_comparison.py --users 20000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recommender.baselines import ItemCF  # noqa: E402
from recommender.data import load_dataset, n_items  # noqa: E402
from recommender.eval import build_eval_set  # noqa: E402
from recommender.metrics import ndcg_at_k  # noqa: E402
from recommender.models import PNProfile, WithTieBreak  # noqa: E402

K = 10


def top(items: np.ndarray, scores: np.ndarray) -> np.ndarray:
    return items[np.argsort(-scores, kind="stable")[:K]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--users", type=int, default=20000)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--out", default="outputs/protocol_comparison.md")
    args = parser.parse_args()

    t0 = time.time()
    data = load_dataset(args.processed)
    ev = build_eval_set(data, n_users=args.users, seed=0, min_item_count=20)
    counts = np.bincount(data["train"]["item"], minlength=n_items(data)).astype(np.float64)
    models = {
        "itemcf（仅 4–5 星）": WithTieBreak(ItemCF(data, min_rating=4.0), counts),
        "itemcf-all（1–5 星）": WithTieBreak(ItemCF(data, min_rating=0.0), counts),
        f"pn-profile（α={args.alpha}）": WithTieBreak(PNProfile(data, alpha=args.alpha), counts),
    }

    va = data["valid"]
    valid_map = {int(u): (int(i), float(r)) for u, i, r in zip(va["user"], va["item"], va["rating"])}
    tr = data["train"]
    order = np.argsort(tr["user"], kind="stable")
    tr_users, tr_items = tr["user"][order], tr["item"][order]

    # 为协议 C 找可用用户：valid 评 1–2 星、且该商品不在训练集
    heldout: dict[int, int] = {}
    for pos, user in enumerate(ev["users"]):
        user = int(user)
        entry = valid_map.get(user)
        if entry is None:
            continue
        held, rating = entry
        if rating > 2.0 or held == int(ev["test_items"][pos]):
            continue
        lo = np.searchsorted(tr_users, user, "left")
        hi = np.searchsorted(tr_users, user, "right")
        if held in set(tr_items[lo:hi].tolist()):
            continue
        heldout[user] = held

    results: dict[str, dict[str, dict]] = {"A": {}, "B": {}, "C": {}}
    for name, model in models.items():
        nd_a, hr_a, neg_a = [], [], []
        nd_b, hr_b = [], []
        nd_c, hit_c, pct_c = [], [], []
        for pos, user in enumerate(ev["users"]):
            user = int(user)
            test_item = int(ev["test_items"][pos])
            base = ev["items"][ev["indptr"][pos] : ev["indptr"][pos + 1]]
            neg_len = int(ev["neg_len"][pos])
            rank_pos = len(base) - 1 - neg_len
            train_negs = set(base[rank_pos : len(base) - 1].tolist())

            # A：全部候选
            s_a = np.asarray(model.score(user, base), dtype=np.float64)
            t_a = top(base, s_a)
            nd_a.append(ndcg_at_k(t_a, {test_item}, K))
            hr_a.append(float(test_item in t_a))
            neg_a.append(len(set(t_a.tolist()) & train_negs) / K)

            # B：只留 99 个随机 + 测试项
            cand_b = np.concatenate([base[: len(base) - 1 - neg_len], [test_item]]).astype(np.int32)
            s_b = np.asarray(model.score(user, cand_b), dtype=np.float64)
            t_b = top(cand_b, s_b)
            nd_b.append(ndcg_at_k(t_b, {test_item}, K))
            hr_b.append(float(test_item in t_b))

            # C：99 个随机 + held-out 负例 + 测试项
            if user in heldout:
                held = heldout[user]
                cand_c = np.concatenate([cand_b[:-1], [held, test_item]]).astype(np.int32)
                s_c = np.asarray(model.score(user, cand_c), dtype=np.float64)
                order_c = np.argsort(-s_c, kind="stable")
                t_c = cand_c[order_c[:K]]
                nd_c.append(ndcg_at_k(t_c, {test_item}, K))
                hit_c.append(float(held in t_c))
                pct_c.append(float(np.where(order_c == len(cand_c) - 2)[0][0]) / (len(cand_c) - 1))

        results["A"][name] = {"ndcg@10": float(np.mean(nd_a)), "hr@10": float(np.mean(hr_a)),
                              "neg-rate@10": float(np.mean(neg_a)), "users": len(nd_a)}
        results["B"][name] = {"ndcg@10": float(np.mean(nd_b)), "hr@10": float(np.mean(hr_b)),
                              "users": len(nd_b)}
        results["C"][name] = {"ndcg@10": float(np.mean(nd_c)), "heldout-hit@10": float(np.mean(hit_c)),
                              "heldout-rank-pct": float(np.mean(pct_c)), "users": len(nd_c)}
        print(f"[{time.time()-t0:.0f}s] {name}: A {results['A'][name]['ndcg@10']:.4f} "
              f"B {results['B'][name]['ndcg@10']:.4f} C {results['C'][name]['ndcg@10']:.4f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(f"# 三种评估协议对照\n\n用户 {len(ev['users'])}（seed 0），held-out 协议 "
                 f"{results['C'][next(iter(models))]['users']} 人。\n\n")
        fh.write("| 方法 | A 原协议 NDCG | A neg-rate | B 标准 NDCG | C held-out NDCG | C 负例进前十 |\n")
        fh.write("| --- | --- | --- | --- | --- | --- |\n")
        for name in models:
            a, b, c = results["A"][name], results["B"][name], results["C"][name]
            fh.write(f"| {name} | {a['ndcg@10']:.4f} | {a['neg-rate@10']:.4f} | "
                     f"{b['ndcg@10']:.4f} | {c['ndcg@10']:.4f} | {c['heldout-hit@10']:.4f} |\n")
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"written: {out}（{time.time()-t0:.0f}s）")


if __name__ == "__main__":
    main()
