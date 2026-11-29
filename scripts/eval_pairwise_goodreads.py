"""Goodreads 两两画像模型评测：协议一（99 随机）与协议二（真实漏斗 L1/L2 重排）。

协议一：99 随机未读 pool 书 + 目标，A/B 位置随机，rank = 1+被负例赢对数
        （与 Amazon 版 eval_sampled_pairwise 同口径）。
协议二：复用 run_goodreads_recall 的真实候选（协同 top-500 ∪ 文本 top-500，均
        830 本）→ L1 按 B（或 B−αD+βA）取 top-K → L2 两两画像重排 → NDCG@10
        （未召回按 0）。对照 = L1-only（0.01298）。

    cd reco-goodreads（startlux venv 跑，需 torch）
    PYTHONPATH=src:scripts:../reco_alg-data-mining/startlux_service \\
      ../reco_alg-data-mining/startlux_service/.venv/bin/python \\
      scripts/eval_pairwise_goodreads.py --protocol 1 --users 1000
    ... --protocol 2 --users 1500 --topk 30
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROC = Path("data/processed_goodreads")
OUTP = Path("outputs/profiles_pool")
T0 = time.perf_counter()
INSTRUCTIONS = ("Based on the reader's taste profile, which of these two books would "
                "the reader enjoy more? Choose the one they'd like better.")
INSTRUCTIONS_RAW = ("Based on the reader's reading history, which of these two books would "
                    "the reader enjoy more? Choose the one they'd like better.")


def load_model(adapter, model_path="/data/AI/StartLux-Decision-0.8B"):
    from jev_pairwise import _PairwiseLM
    from jev_train import load_text_model
    from transformers import AutoTokenizer
    from startlux_decision import jevfmt as JJ
    tok = AutoTokenizer.from_pretrained(model_path)
    letters = JJ.check_tokenizer(tok)
    obj, body = load_text_model(model_path, "cuda")
    head = obj.get_output_embeddings().weight
    rows = head.index_select(0, torch.tensor(letters, device=head.device)).float().detach()
    if adapter:
        from peft import PeftModel
        body = PeftModel.from_pretrained(body, adapter).merge_and_unload()
    return _PairwiseLM(obj, body, rows, tok, "cuda")


def opt_text(it, item_prof, title_of):
    p = item_prof.get(str(int(it)))
    if p:
        return p
    return title_of(int(it))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["1", "2"], required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--options-source", choices=["profile", "raw"], default="profile")
    ap.add_argument("--users", type=int, default=1000)
    ap.add_argument("--n-neg", type=int, default=99, help="协议一负例数")
    ap.add_argument("--recall-k", type=int, default=500, help="协议二每路召回")
    ap.add_argument("--topk", type=int, default=30, help="协议二 L1 截断后交给 L2 的候选数")
    ap.add_argument("--l1-alpha", type=float, default=0.0, help="协议二 L1 的 α（D 惩罚）")
    ap.add_argument("--l1-beta", type=float, default=0.0, help="协议二 L1 的 β（属性）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs-chunk", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from profiles_common import pool_ids, user_hist, val_eval, test_eval, train_loo
    from recommender.goodreads import load_goodreads, n_items, n_users

    data = load_goodreads(str(PROC / "goodreads.npz"))
    pool = pool_ids(data)
    ptr, items_full, ratings_full = user_hist(data)

    meta_title = {}
    for line in (PROC / "book_text.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            meta_title[parts[0]] = parts[1]
    books = (PROC / "books.txt").read_text(encoding="utf-8").split()
    b2i = {b: i for i, b in enumerate(books)}

    item_prof = user_prof = {}
    if args.options_source == "profile":
        up_file = {"1": "test_user_profiles.json", "2": "test_user_profiles.json"}.get(
            args.protocol, "test_user_profiles.json")
        user_prof = json.loads((OUTP / up_file).read_text())
        item_prof = json.loads((OUTP / "item_profiles.json").read_text())

    def title_of(it):
        return meta_title.get(books[int(it)], books[int(it)])

    model = load_model(args.adapter)
    print(f"model loaded adapter={args.adapter or 'zero-shot'} "
          f"{time.perf_counter() - T0:.0f}s", flush=True)

    if args.protocol == "1":
        ev = test_eval(data, args.users)
        users, targets = ev["users"].astype(np.int64), ev["targets"].astype(np.int64)
        seen = {}
        for split in (data["train"], data["valid"]):
            for u, i in zip(split["user"], split["item"]):
                seen.setdefault(int(u), set()).add(int(i))
        neg_items = {}
        for pos, u in enumerate(users):
            u = int(u)
            rng_u = np.random.default_rng([args.seed, u])
            s = seen.get(u, set())
            draw = pool[rng_u.integers(0, len(pool), size=args.n_neg + 10)]
            bad = np.isin(draw, list(s)) | (draw == targets[pos])
            while bad.any():
                draw[bad] = pool[rng_u.integers(0, len(pool), size=int(bad.sum()))]
                bad = np.isin(draw, list(s)) | (draw == targets[pos])
            neg_items[u] = draw[: args.n_neg].tolist()
        k = 10
        ndcg = np.zeros(len(users))
        ranks = np.zeros(len(users), dtype=np.int64)
        instr = INSTRUCTIONS if args.options_source == "profile" else INSTRUCTIONS_RAW
        for pos, u in enumerate(users):
            u = int(u)
            rng_u = np.random.default_rng([args.seed + 777, u])
            if args.options_source == "profile":
                state = user_prof.get(str(u))
                n_fb = 0
                if state is None:
                    n_fb = 1
                    s, e = ptr[u], ptr[u + 1]
                    state = f"({e - s} books rated)"  # 缺失告警由外层统计
            else:
                s, e = ptr[u], ptr[u + 1]
                lines = [f"The reader has rated {e - s} books."]
                for j in range(max(0, e - 12), e):
                    rr = int(min(max(round(float(ratings_full[j])), 1), 5))
                    lines.append(f"{'★' * rr}{'☆' * (5 - rr)} {title_of(int(items_full[j]))}")
                state = "\n".join(lines)
            tgt_text = opt_text(int(targets[pos]), item_prof, title_of)
            questions = {}
            for qi, neg in enumerate(neg_items[u]):
                nt = opt_text(int(neg), item_prof, title_of)
                if rng_u.random() < 0.5:
                    questions[f"q{qi}"] = {"type": "choice", "instructions": instr,
                                           "criteria": {"A": tgt_text, "B": nt}, "_tgt": "A"}
                else:
                    questions[f"q{qi}"] = {"type": "choice", "instructions": instr,
                                           "criteria": {"A": nt, "B": tgt_text}, "_tgt": "B"}
            losses = 0
            qids = list(questions)
            for c in range(0, len(qids), args.pairs_chunk):
                chunk = {q: {kk: vv for kk, vv in questions[q].items() if not kk.startswith("_")}
                         for q in qids[c: c + args.pairs_chunk]}
                answers, _ = model.decide(state, chunk)
                for q in qids[c: c + args.pairs_chunk]:
                    p = answers[q]["probabilities"]
                    tp = p.get(questions[q]["_tgt"], 0.0)
                    np_ = p.get("B" if questions[q]["_tgt"] == "A" else "A", 0.0)
                    if np_ > tp:
                        losses += 1
            rank = 1 + losses
            ranks[pos] = rank
            ndcg[pos] = 1.0 / math.log2(rank + 1) if rank <= k else 0.0
            if pos % 100 == 0:
                print(f"  {pos}/{len(users)} ndcg={ndcg[:pos + 1].mean():.4f} "
                      f"{time.perf_counter() - T0:.0f}s", flush=True)
        result = {"protocol": 1, "users": len(users), "n_neg": args.n_neg,
                  "options_source": args.options_source, "adapter": args.adapter or "zero-shot",
                  "ndcg@10": float(ndcg.mean()), "recall@10": float((ranks <= 10).mean()),
                  "median_rank": float(np.median(ranks))}
        out = args.out or f"outputs/gr_sampled_{args.options_source}_{args.users}{'_ft' if args.adapter else '_zs'}.json"
        Path(out).write_text(json.dumps({**result, "ranks": ranks.tolist()}, ensure_ascii=False))
        print(json.dumps({k: v for k, v in result.items() if k != "ranks"}, ensure_ascii=False))
        return

    # ---- 协议二：真实漏斗 L1/L2 ----
    from run_goodreads_recall import (load_reviews, text_matrix_builder)  # noqa
    raise SystemExit("协议二重排在 build_goodreads_l2.py 单独实现（见后续）")


if __name__ == "__main__":
    main()
