"""本地 0.8B StartLux-Decision 两两 choice 排序（零样本）。

对每个用户：取 top-K 候选（按召回 union 顺序），全配对两两比较
（"用户会更喜欢 A 还是 B？"），按胜率（胜场概率和）排名 → top-10 → NDCG@10。

    cd startlux_service
    PYTHONPATH=src:$PWD .venv/bin/python ../../reco-recall/scripts/jev_pairwise.py \
        --users 100 --topk 30
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from jev_data import load_titles_meta
from recommender.metrics import ndcg_at_k, recall_at_k
from startlux_decision.model import StartLuxDecision

T0 = time.perf_counter()
INSTRUCTIONS = ("Based on the user's taste profile, which of these two movies would "
                "the user rate higher? Choose the one they'd enjoy more.")


class _PairwiseLM:
    """基座+adapter 的两两 choice 决策（与 TextDecision.choice_probs 接口一致）。"""
    def __init__(self, model_obj, body, letter_rows, tok, device):
        self.body = body.eval()
        self.letter_rows = letter_rows
        self.tok = tok
        self.device = device
        self.pad = tok.pad_token_id

    @torch.no_grad()
    def choice_probs(self, state, instructions, options, temperature=1.0):
        from startlux_decision import jevfmt as JJ
        row = {"type": "choice", "state": state, "instructions": instructions, "options": options}
        ids, order = JJ.render_ids(row, self.tok, max_length=8192)
        arr = torch.tensor([ids], device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            hidden = self.body(input_ids=arr, use_cache=False, return_dict=True).last_hidden_state
        h = hidden[0, -1].float()
        logits = (h @ self.letter_rows.T)[: len(options)] / temperature
        p = torch.softmax(logits, dim=-1).cpu().numpy()
        return {opt["id"]: float(p[i]) for i, opt in enumerate(options)}

    @torch.no_grad()
    def decide(self, state, questions, temperature=1.0):
        """多问题批量：questions: {qid: {type:choice, instructions, criteria:{id:text}}}。

        state 可为单个字符串（全部问题共用）或与 questions 等长的列表（逐问题状态，
        用于跨用户批量化）。"""
        from startlux_decision import jevfmt as JJ
        state_list = state if isinstance(state, list) else None
        qids, rows, all_opts = [], [], []
        for k, (qid, q) in enumerate(questions.items()):
            opts = [{"id": k2, "criterion": v} for k2, v in q["criteria"].items()]
            row = {"type": q["type"],
                   "state": state_list[k] if state_list is not None else state,
                   "instructions": q["instructions"], "options": opts}
            ids, order = JJ.render_ids(row, self.tok, max_length=8192)
            qids.append(qid)
            rows.append(ids)
            all_opts.append(opts)
        maxlen = max(len(x) for x in rows)
        arr = np.full((len(rows), maxlen), self.tok.vocab_size if hasattr(self.tok,'vocab_size') else 151936, dtype=np.int64)
        pad = np.ones((len(rows), maxlen), dtype=bool)
        for r, ids in enumerate(rows):
            arr[r, :len(ids)] = ids
            pad[r, :len(ids)] = False
        arr_t = torch.from_numpy(arr).to(self.device)
        pad_t = torch.from_numpy(pad).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            hidden = self.body(input_ids=arr_t, attention_mask=~pad_t, use_cache=False, return_dict=True).last_hidden_state
        idx = torch.arange(len(rows), device=self.device)
        lens = torch.tensor([len(x) for x in rows], device=self.device)
        h = hidden[idx, lens - 1].float()
        logits = (h @ self.letter_rows.T) / temperature
        answers = {}
        for i, (qid, opts) in enumerate(zip(qids, all_opts)):
            p = torch.softmax(logits[i, :len(opts)], dim=-1).cpu().numpy()
            answers[qid] = {"probabilities": {opt["id"]: float(p[j]) for j, opt in enumerate(opts)}}
        return answers, {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/AI/StartLux-Decision-0.8B")
    ap.add_argument("--adapter", default=None, help="LoRA adapter 目录；提供时 --model 为基座")
    ap.add_argument("--candidates", default="outputs/funnel2_k100.npz")
    ap.add_argument("--profiles-dir", default="outputs/profiles_llm")
    ap.add_argument("--out", default=None)
    ap.add_argument("--users", type=int, default=100)
    ap.add_argument("--topk", type=int, default=30, help="取前多少候选做两两比较")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--desc-chars", type=int, default=140)
    args = ap.parse_args()

    item_prof = json.loads(Path(args.profiles_dir, "item_profiles.json").read_text())
    user_prof = json.loads(Path(args.profiles_dir, "user_profiles.json").read_text())
    _, titles, meta = load_titles_meta()
    items_txt = Path("data/processed/items.txt").read_text().split()

    z = np.load(args.candidates)
    users, targets, cand, indptr = z["users"], z["targets"], z["cand"], z["indptr"]
    n = min(args.users, len(users))
    print(f"users={n} topk={args.topk} item_prof={len(item_prof)} user_prof={len(user_prof)}",
          flush=True)

    def cand_text(it):
        it = int(it)
        p = item_prof.get(str(it))
        if p:
            return p
        asin = items_txt[it]
        t = titles.get(asin, asin)
        m = meta.get(asin, "")
        if m.startswith(t):
            m = m[len(t):].strip()
        return f"{t} — {m[:args.desc_chars]}" if m else t

    if args.adapter:
        from jev_train import load_text_model
        from transformers import AutoTokenizer
        from startlux_decision import jevfmt as JJ
        tok = AutoTokenizer.from_pretrained(args.model)
        letters = JJ.check_tokenizer(tok)
        model_obj, body = load_text_model(args.model, "cuda")
        head = model_obj.get_output_embeddings().weight
        letter_rows = head.index_select(0, torch.tensor(letters, device=head.device)).float().detach()
        from peft import PeftModel
        body = PeftModel.from_pretrained(body, args.adapter).merge_and_unload()
        model = _PairwiseLM(model_obj, body, letter_rows, tok, "cuda")
    else:
        model = StartLuxDecision(args.model, images=False)
    print(f"model loaded {time.perf_counter() - T0:.0f}s", flush=True)

    k = args.k
    ndcg = np.zeros(n)
    recall = np.zeros(n)
    max_c = int(np.diff(indptr).max())
    scores_pad = np.zeros((n, max_c), dtype=np.float32)
    cand_pad = np.zeros((n, max_c), dtype=np.int64)
    sizes = np.diff(indptr)

    for pos in range(n):
        u = str(int(users[pos]))
        s, e = indptr[pos], indptr[pos + 1]
        cands = cand[s:e][: args.topk]
        nc = len(cands)
        state = user_prof.get(u, "A movie viewer with varied tastes.")
        texts = [cand_text(it) for it in cands]
        # 全配对的提问（i<j），每个 pair 一个 2 选项 choice
        pairs = [(i, j) for i in range(nc) for j in range(i + 1, nc)]
        questions = {}
        for qi, (i, j) in enumerate(pairs):
            questions[f"q{qi}"] = {
                "type": "choice", "instructions": INSTRUCTIONS,
                "criteria": {"A": texts[i], "B": texts[j]}}
        answers, _ = model.decide(state, questions)
        win = np.zeros(nc, dtype=np.float32)
        for qi, (i, j) in enumerate(pairs):
            p = answers[f"q{qi}"]["probabilities"]
            pa, pb = p.get("A", 0.5), p.get("B", 0.5)
            win[i] += pa
            win[j] += pb
        # 排名：两两胜率之和
        order = np.argsort(-win, kind="stable")
        top = cands[order[:k]]
        ndcg[pos] = ndcg_at_k(top, {int(targets[pos])}, k)
        recall[pos] = recall_at_k(top, {int(targets[pos])}, k)
        scores_pad[pos, :nc] = win
        cand_pad[pos, :nc] = cands
        if pos % 20 == 0:
            print(f"  {pos}/{n} ndcg={ndcg[:pos + 1].mean():.4f} "
                  f"{time.perf_counter() - T0:.0f}s", flush=True)

    result = {"users": n, "topk": args.topk, "ndcg@10": float(ndcg.mean()),
              "recall@10": float(recall.mean())}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    out = args.out or str(Path(args.candidates).with_suffix("")) + "_pairwisescores.npz"
    np.savez(out, users=users[:n], targets=targets[:n], cand=cand_pad,
             scores=scores_pad, sizes=sizes[:n], ndcg=ndcg, recall=recall)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
