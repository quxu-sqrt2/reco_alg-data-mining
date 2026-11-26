"""held-out 负例评估：负例不参与画像构建。

组内评审指出：原协议把训练集里的负反馈商品同时用于构建画像和作为候选，
neg-rate 接近同义反复——减分项作用在它自己身上，当然排不下去。

这里改用 held-out 负例：valid 中评 1–2 星的交互从未进入 train（也就从未
进入画像），用它检验负反馈能否泛化到"没见过的讨厌商品"。

候选集 = 99 个随机未交互 + 1 个 held-out 负例 + 测试项。
另外按测试项本身的评分分层，看 last_out 把低分交互当正例带来的影响。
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--users", type=int, default=20000)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default="outputs/heldout_negatives.md")
    args = parser.parse_args()

    t0 = time.time()
    data = load_dataset(args.processed)
    ev = build_eval_set(data, n_users=args.users, seed=0, min_item_count=20)
    counts = np.bincount(data["train"]["item"], minlength=n_items(data)).astype(np.float64)

    va, te, tr = data["valid"], data["test"], data["train"]
    valid_map = {int(u): (int(i), float(r)) for u, i, r in zip(va["user"], va["item"], va["rating"])}
    test_rating = {int(u): float(r) for u, r in zip(te["user"], te["rating"])}

    order = np.argsort(tr["user"], kind="stable")
    tr_items = tr["item"][order]
    tr_users = tr["user"][order]

    itemcf = WithTieBreak(ItemCF(data), counts, name="itemcf")
    pn = WithTieBreak(PNProfile(data, alpha=args.alpha), counts, name=f"pn(α={args.alpha})")

    rows = []
    skipped_no_valid = skipped_valid_positive = skipped_in_train = 0
    for pos, user in enumerate(ev["users"]):
        user = int(user)
        test_item = int(ev["test_items"][pos])
        entry = valid_map.get(user)
        if entry is None:
            skipped_no_valid += 1
            continue
        held, held_rating = entry
        if held_rating > 2.0:
            skipped_valid_positive += 1
            continue
        if held == test_item:
            continue
        lo = np.searchsorted(tr_users, user, side="left")
        hi = np.searchsorted(tr_users, user, side="right")
        if held in set(tr_items[lo:hi].tolist()):
            skipped_in_train += 1
            continue

        base = ev["items"][ev["indptr"][pos] : ev["indptr"][pos] + 99]  # 99 个随机未交互
        cand = np.concatenate([base, [held, test_item]]).astype(np.int32)

        s_cf = np.asarray(itemcf.score(user, cand), dtype=np.float64)
        s_pn = np.asarray(pn.score(user, cand), dtype=np.float64)
        o_cf = np.argsort(-s_cf, kind="stable")
        o_pn = np.argsort(-s_pn, kind="stable")
        top_cf, top_pn = cand[o_cf[: args.k]], cand[o_pn[: args.k]]

        rows.append({
            "held_in_cf": int(held in top_cf),
            "held_in_pn": int(held in top_pn),
            "rank_pct_cf": float(np.where(o_cf == len(cand) - 2)[0][0]) / (len(cand) - 1),
            "rank_pct_pn": float(np.where(o_pn == len(cand) - 2)[0][0]) / (len(cand) - 1),
            "ndcg_cf": ndcg_at_k(top_cf, {test_item}, args.k),
            "ndcg_pn": ndcg_at_k(top_pn, {test_item}, args.k),
            "top10_changed": int(set(top_cf.tolist()) != set(top_pn.tolist())),
            "test_rating": test_rating.get(user, np.nan),
        })

    n = len(rows)
    print(f"[{time.time()-t0:.0f}s] 可用用户 {n}（无 valid {skipped_no_valid}，valid 非低分 "
          f"{skipped_valid_positive}，valid 同时在 train {skipped_in_train}）", flush=True)

    arr = {key: np.array([r[key] for r in rows], dtype=np.float64) for key in
           ("held_in_cf", "held_in_pn", "rank_pct_cf", "rank_pct_pn",
            "ndcg_cf", "ndcg_pn", "top10_changed")}
    hard = arr["held_in_cf"] > 0

    summary = {
        "users": n,
        "heldout_hit@10_itemcf": float(arr["held_in_cf"].mean()),
        f"heldout_hit@10_pn(α={args.alpha})": float(arr["held_in_pn"].mean()),
        "heldout_mean_rank_pct_itemcf": float(arr["rank_pct_cf"].mean()),
        "heldout_mean_rank_pct_pn": float(arr["rank_pct_pn"].mean()),
        "hard_cases": int(hard.sum()),
        "hard_removed_by_pn": float(arr["held_in_pn"][hard].size and
                                    (arr["held_in_pn"][hard] == 0).mean()),
        "ndcg@10_itemcf": float(arr["ndcg_cf"].mean()),
        "ndcg@10_pn": float(arr["ndcg_pn"].mean()),
        "top10_changed_share": float(arr["top10_changed"].mean()),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)

    # 测试项评分分层
    tr_arr = np.array([r["test_rating"] for r in rows])
    like = tr_arr >= 4.0
    low = tr_arr <= 3.0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("# held-out 负例评估\n\n")
        fh.write(f"用户 {n}（valid 项评 1–2 星、未进入训练集），α={args.alpha}，k={args.k}。\n")
        fh.write(f"候选集 = 99 个随机未交互 + 1 个 held-out 负例 + 测试项。\n\n")
        fh.write("| 指标 | itemcf（仅正反馈） | 正负画像 |\n| --- | --- | --- |\n")
        fh.write(f"| held-out 负例进前十的比例 | {summary['heldout_hit@10_itemcf']:.4f} | "
                 f"{summary[f'heldout_hit@10_pn(α={args.alpha})']:.4f} |\n")
        fh.write(f"| held-out 负例平均排名分位（越小越靠前） | {summary['heldout_mean_rank_pct_itemcf']:.4f} | "
                 f"{summary['heldout_mean_rank_pct_pn']:.4f} |\n")
        fh.write(f"| NDCG@10 | {summary['ndcg@10_itemcf']:.4f} | {summary['ndcg@10_pn']:.4f} |\n")
        fh.write(f"| top-10 发生变化的用户比例 | — | {summary['top10_changed_share']:.2%} |\n\n")
        fh.write(f"\"硬案例\"（itemcf 把 held-out 负例排进前十）共 {summary['hard_cases']} 人，"
                 f"其中 {summary['hard_removed_by_pn']:.1%} 被正负画像移出前十。\n\n")
        fh.write(f"分层的测试项评分：≥4 星 {int(like.sum())} 人，≤3 星 {int(low.sum())} 人。\n")
        if like.any():
            fh.write(f"- 测试项 ≥4 星：NDCG itemcf {arr['ndcg_cf'][like].mean():.4f}，"
                     f"pn {arr['ndcg_pn'][like].mean():.4f}\n")
        if low.any():
            fh.write(f"- 测试项 ≤3 星：NDCG itemcf {arr['ndcg_cf'][low].mean():.4f}，"
                     f"pn {arr['ndcg_pn'][low].mean():.4f}\n")
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"written: {out}（{time.time()-t0:.0f}s）")


if __name__ == "__main__":
    main()
