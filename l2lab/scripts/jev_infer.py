"""用微调后的文本-only 决策模型对漏斗候选做 wide-choice 重排。

自实现 _wide 锦标赛（与 StartLux-Decision 相同逻辑）：>26 选项分组（25/组）、
每组 top-3 晋级、决赛合并（residual 混合）。输出每候选概率 → 排名 → NDCG@10，
并存盘供与 LGBM 融合。

    cd startlux_service
    PYTHONPATH=src:$PWD .venv/bin/python ../../reco-recall/scripts/jev_infer.py \
        --merged outputs/jev_lora_2b/merged_ep0 --candidates outputs/funnel2_k100.npz \
        --item-stats
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rank_data import user_csr
from recall_common import load_all
from recommender.metrics import ndcg_at_k, recall_at_k
from jev_data import build_state, INSTRUCTIONS, load_titles_meta, option_text
from jev_train import load_text_model
from startlux_decision import jevfmt as J
from transformers import AutoTokenizer

T0 = time.perf_counter()
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class TextDecision:
    def __init__(self, merged, device="cuda", adapter=None):
        base = merged if adapter is None else adapter.get("base", merged)
        self.tok = AutoTokenizer.from_pretrained(base)
        self.letters = J.check_tokenizer(self.tok)
        self.model, self.body = load_text_model(base, device)
        if adapter is not None:
            from peft import PeftModel
            self.body = PeftModel.from_pretrained(self.body, adapter["adapter"])
            self.body = self.body.merge_and_unload()
            self.body.eval()
        else:
            self.body.eval()
        head = self.model.get_output_embeddings().weight
        self.letter_rows = head.index_select(
            0, torch.tensor(self.letters, device=head.device)).float().detach()
        self.device = device
        self.pad = self.tok.pad_token_id

    @torch.no_grad()
    def choice_probs(self, state, instructions, options, temperature=1.0):
        """options: [{id, criterion}] (<=26) -> {id: prob}。"""
        row = {"type": "choice", "state": state, "instructions": instructions,
               "options": options}
        ids, order = J.render_ids(row, self.tok, max_length=8192)
        arr = torch.tensor([ids], device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            hidden = self.body(input_ids=arr, use_cache=False,
                               return_dict=True).last_hidden_state
        h = hidden[0, -1].float()
        logits = (h @ self.letter_rows.T)[: len(options)] / temperature
        p = torch.softmax(logits, dim=-1).cpu().numpy()
        return {opt["id"]: float(p[i]) for i, opt in enumerate(options)}

    def wide_choice(self, state, instructions, criteria, group=25, keep=3,
                    residual=1e-3, temperature=1.0):
        """criteria: {id: text} (>26 自动锦标赛) -> {id: prob}。"""
        keys = list(criteria)
        if len(keys) <= 26:
            opts = [{"id": k, "criterion": criteria[k]} for k in keys]
            return self.choice_probs(state, instructions, opts, temperature)
        n_groups = -(-len(keys) // group)
        size, extra = divmod(len(keys), n_groups)
        groups, start = [], 0
        for g in range(n_groups):
            end = start + size + (1 if g < extra else 0)
            groups.append(keys[start:end])
            start = end
        first_p = {}
        finalists = []
        for g in groups:
            opts = [{"id": k, "criterion": criteria[k]} for k in g]
            p = self.choice_probs(state, instructions, opts, temperature)
            first_p.update(p)
            finalists.extend(sorted(g, key=lambda k: -p[k])[:keep])
        if len(finalists) > 26:
            final_p = self.wide_choice(state, instructions,
                                       {k: criteria[k] for k in finalists},
                                       group, keep, residual, temperature)
        else:
            opts = [{"id": k, "criterion": criteria[k]} for k in finalists]
            final_p = self.choice_probs(state, instructions, opts, temperature)
        rest = [k for k in keys if k not in set(finalists)]
        mass = sum(first_p[k] for k in rest) or 1.0
        probs = {k: final_p[k] * (1 - residual) for k in finalists}
        probs.update({k: residual * first_p[k] / mass for k in rest})
        z = sum(probs.values())
        return {k: v / z for k, v in probs.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--users", type=int, default=100000)
    ap.add_argument("--max-history", type=int, default=12)
    ap.add_argument("--title-chars", type=int, default=60)
    ap.add_argument("--desc-chars", type=int, default=100)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--item-stats", action="store_true")
    args = ap.parse_args()

    data = load_all()
    items_txt, titles, meta = load_titles_meta()
    tr, va = data["train"], data["valid"]
    merged = {k: np.concatenate([tr[k], va[k]]) for k in tr}
    mdata = dict(data)
    mdata["train"] = merged
    ptr, items_full, ratings_full = user_csr(mdata)

    stats = None
    if args.item_stats:
        from recommender.data import n_items
        tr0 = data["train"]
        cnt = np.bincount(tr0["item"], minlength=n_items(data)).astype(np.float64)
        sums = np.bincount(tr0["item"], weights=tr0["rating"].astype(np.float64),
                           minlength=n_items(data))
        mean = np.divide(sums, cnt, out=np.zeros_like(sums), where=cnt > 0)
        stats = (cnt, mean)

    z = np.load(args.candidates)
    users, targets, cand, indptr = z["users"], z["targets"], z["cand"], z["indptr"]
    n = min(args.users, len(users))
    print(f"users={n} item_stats={args.item_stats} {time.perf_counter() - T0:.0f}s", flush=True)

    model = TextDecision(args.merged)
    print(f"model loaded {time.perf_counter() - T0:.0f}s", flush=True)

    k = args.k
    ndcg = np.zeros(n)
    recall = np.zeros(n)
    max_c = int(np.diff(indptr).max())
    llm_scores = np.zeros((n, max_c), dtype=np.float32)
    cand_pad = np.zeros((n, max_c), dtype=np.int64)
    sizes = np.diff(indptr)
    for pos in range(n):
        u = int(users[pos])
        s, e = indptr[pos], indptr[pos + 1]
        cands = cand[s:e]
        hs, he = ptr[u], ptr[u + 1]
        state = build_state(items_full[hs:he], ratings_full[hs:he],
                            items_txt, titles, args.max_history, args.title_chars)
        criteria = {f"opt_{k2}": option_text(int(it), items_txt, titles, meta,
                                             args.desc_chars, stats)
                    for k2, it in enumerate(cands)}
        probs = model.wide_choice(state, INSTRUCTIONS, criteria,
                                  temperature=args.temperature)
        sc = np.array([probs.get(f"opt_{k2}", 0.0) for k2 in range(len(cands))],
                      dtype=np.float32)
        llm_scores[pos, : len(cands)] = sc
        cand_pad[pos, : len(cands)] = cands
        top = cands[np.argsort(-sc, kind="stable")[:k]]
        ndcg[pos] = ndcg_at_k(top, {int(targets[pos])}, k)
        recall[pos] = recall_at_k(top, {int(targets[pos])}, k)
        if pos % 100 == 0:
            print(f"  {pos}/{n} ndcg={ndcg[:pos + 1].mean():.4f} "
                  f"{time.perf_counter() - T0:.0f}s", flush=True)

    result = {"users": n, "ndcg@10": float(ndcg.mean()), "recall@10": float(recall.mean())}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    out = args.out or args.candidates.replace(".npz", "_jevscores.npz")
    np.savez(out, users=users[:n], targets=targets[:n], cand=cand_pad,
             scores=llm_scores, sizes=sizes[:n], ndcg=ndcg, recall=recall)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
