"""Goodreads 上的主实验：共享相似度 + 负反馈惩罚 + 评论属性。

S(u,i) = normalize(B) − alpha·normalize(D) + beta·A
B：全部训练交互的 ItemCF 分数
D：候选与用户训练期低分书平均相似度
A：用户属性关注度 × 图书属性口碑
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recommender.baselines import ItemCF, Popularity  # noqa: E402
from recommender.goodreads import build_eval, load_goodreads, n_items, n_users  # noqa: E402
from recommender.metrics import ndcg_at_k, recall_at_k  # noqa: E402
from recommender.models import WithTieBreak, _minmax  # noqa: E402


def sum_rows(matrix: csr_matrix, idx: np.ndarray) -> csr_matrix:
    if len(idx) == 0:
        return csr_matrix((1, matrix.shape[1]), dtype=matrix.dtype)
    block = matrix[idx]
    total = block[0]
    for r in range(1, block.shape[0]):
        total = total + block[r]
    return total


def evaluate(model, ev: dict, k: int = 10, with_penalty=None) -> dict:
    ndcg, recall, lowhit = [], [], []
    neg_users = 0
    for pos, u in enumerate(ev["users"]):
        u = int(u)
        cand = ev["items"][ev["indptr"][pos] : ev["indptr"][pos + 1]]
        test_item = int(ev["test_items"][pos])
        neg_len = int(ev["neg_len"][pos])
        lows = set(cand[len(cand) - 1 - neg_len : len(cand) - 1].tolist())
        score = np.asarray(model.score(u, cand), dtype=np.float64)
        top = cand[np.argsort(-score, kind="stable")[:k]]
        ndcg.append(ndcg_at_k(top, {test_item}, k))
        recall.append(recall_at_k(top, {test_item}, k))
        hit = len(set(top.tolist()) & lows) / k
        lowhit.append(hit)
        if neg_len:
            neg_users += 1
    n = len(ndcg)
    return {
        "users": n,
        "ndcg@10": float(np.mean(ndcg)),
        "recall@10": float(np.mean(recall)),
        "low-hit@10": float(np.mean(lowhit)),
        "users-with-low": neg_users,
        "low-hit@10|有低分测试": float(np.mean([h for h, l in zip(lowhit, [ev["neg_len"][i] > 0 for i in range(n)]) if l])) if neg_users else 0.0,
    }


class SharedPenalty:
    """B(u,i) 与 D(u,i) 共用同一套由全部训练交互算出的书籍相似度。"""

    def __init__(self, data, alpha: float = 0.0):
        tr = data["train"]
        nu, ni = n_users(data), n_items(data)
        self.matrix = csr_matrix(
            (np.ones(len(tr["user"]), dtype=np.float32), (tr["user"], tr["item"])),
            shape=(nu, ni),
        ).tocsr()
        norms = np.sqrt(np.asarray(self.matrix.sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        self.by_item = (self.matrix @ diags(1.0 / norms)).T.tocsr()
        likes = tr["rating"] >= 4
        dislikes = tr["rating"] <= 2
        self.pos_items = {}
        self.neg_items = {}
        for u, i in zip(tr["user"][likes], tr["item"][likes]):
            self.pos_items.setdefault(int(u), []).append(int(i))
        for u, i in zip(tr["user"][dislikes], tr["item"][dislikes]):
            self.neg_items.setdefault(int(u), []).append(int(i))
        self.alpha = alpha

    def base(self, u: int, cand: np.ndarray) -> np.ndarray:
        pos = self.pos_items.get(u, [])
        if not pos:
            return np.zeros(len(cand))
        w = sum_rows(self.by_item, np.asarray(pos))
        return np.asarray((self.by_item[cand] @ w.T).todense()).ravel()

    def penalty(self, u: int, cand: np.ndarray) -> np.ndarray:
        neg = self.neg_items.get(u, [])
        if not neg:
            return np.zeros(len(cand))
        w = sum_rows(self.by_item, np.asarray(neg))
        return np.asarray((self.by_item[cand] @ w.T).todense()).ravel() / len(neg)

    def score(self, u: int, cand: np.ndarray) -> np.ndarray:
        b = _minmax(self.base(u, cand))
        if not self.alpha:
            return b
        d = _minmax(self.penalty(u, cand))
        return b - self.alpha * d

    name = "shared-b"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed_goodreads/goodreads.npz")
    parser.add_argument("--users", type=int, default=6000)
    parser.add_argument("--alphas", default="0,0.1,0.2,0.3,0.5")
    parser.add_argument("--out", default="outputs/goodreads_main.md")
    args = parser.parse_args()

    t0 = time.time()
    data = load_goodreads(args.data)
    counts = np.bincount(data["train"]["item"], minlength=n_items(data)).astype(np.float64)
    ev = build_eval(data, n_users_cap=args.users, seed=0, min_item_count=20)
    print(f"[{time.time()-t0:.0f}s] 评估集：{len(ev['users'])} 用户，候选池 {ev['n_items']}", flush=True)

    results = []
    def run(model, name):
        m = evaluate(model, ev)
        m["name"] = name
        results.append(m)
        print(f"  {name}: ndcg={m['ndcg@10']:.4f} recall={m['recall@10']:.4f} "
              f"low-hit={m['low-hit@10']:.4f}", flush=True)
        return m

    run(Popularity(data), "popularity")
    run(WithTieBreak(ItemCF(data, min_rating=4.0), counts), "itemcf-pos")
    run(WithTieBreak(ItemCF(data, min_rating=0.0), counts), "itemcf-all")

    shared = SharedPenalty(data)
    for alpha in [float(x) for x in args.alphas.split(",")]:
        shared.alpha = alpha
        run(shared, f"shared-penalty(α={alpha})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(f"# Goodreads 主实验\n\n用户 {len(ev['users'])}，候选池 {ev['n_items']} 本，"
                 f"候选 = 99 随机未读 + 测试期正例 + 至多 3 个测试期负例。\n\n")
        fh.write("| 方法 | users | NDCG@10 | Recall@10 | low-hit@10 | 有低分的用户 | low-hit|有低分 |\n")
        fh.write("| --- | --- | --- | --- | --- | --- | --- |\n")
        for m in results:
            fh.write(f"| {m['name']} | {m['users']} | {m['ndcg@10']:.4f} | {m['recall@10']:.4f} | "
                     f"{m['low-hit@10']:.4f} | {m['users-with-low']} | {m['low-hit@10|有低分测试']:.4f} |\n")
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"written: {out}（{time.time()-t0:.0f}s）")


if __name__ == "__main__":
    main()
