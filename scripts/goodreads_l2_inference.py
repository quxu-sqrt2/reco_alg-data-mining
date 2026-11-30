"""Local Goodreads LoRA inference; no API credentials or held-out labels needed."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

INSTRUCTIONS = ("Based on the reader's reading history, which of these two books would "
                "the reader enjoy more? Choose the one they'd like better.")


class PairwiseL2:
    def __init__(self, base, adapter, device="cuda", instructions=INSTRUCTIONS):
        from peft import PeftModel
        from transformers import AutoTokenizer, Qwen3_5ForCausalLM

        self.device = device
        self.instructions = instructions
        self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        spec = importlib.util.spec_from_file_location("startlux_jevfmt", Path(base) / "startlux_decision/jevfmt.py")
        self.fmt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.fmt)
        letters = self.fmt.check_tokenizer(self.tokenizer)
        obj = Qwen3_5ForCausalLM.from_pretrained(
            base, dtype=torch.bfloat16, device_map={"": device}, local_files_only=True)
        head = obj.get_output_embeddings().weight
        self.letter_rows = head[letters[:2]].float().detach().clone()
        self.body = PeftModel.from_pretrained(obj.model, adapter).merge_and_unload().eval()
        self.pad = self.tokenizer.pad_token_id

    @torch.inference_mode()
    def probabilities(self, requests, batch_size=4):
        """Return P(A); each request contains only (train history, book A, book B)."""
        rows = []
        for state, a, b in requests:
            row = {"type": "choice", "state": state, "instructions": self.instructions,
                   "options": [{"id": "A", "criterion": a}, {"id": "B", "criterion": b}]}
            ids, _ = self.fmt.render_ids(row, self.tokenizer, max_length=2048)
            rows.append(ids)
        result = np.empty(len(rows), dtype=np.float64)
        # Similar lengths reduce padding and memory use on a laptop GPU.
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            lengths = [len(rows[i]) for i in indices]
            arr = torch.full((len(indices), max(lengths)), self.pad, dtype=torch.long, device=self.device)
            mask = torch.zeros_like(arr)
            for j, i in enumerate(indices):
                arr[j, :lengths[j]] = torch.tensor(rows[i], device=self.device)
                mask[j, :lengths[j]] = 1
            hidden = self.body(input_ids=arr, attention_mask=mask, use_cache=False,
                               return_dict=True).last_hidden_state
            last = hidden[torch.arange(len(indices), device=self.device),
                          torch.tensor(lengths, device=self.device) - 1].float()
            p = torch.softmax(last @ self.letter_rows.T, dim=-1)[:, 0].cpu().numpy()
            if not np.isfinite(p).all():
                raise ValueError("Nonfinite L2 probability")
            result[indices] = p
        return result


def batcher_rounds(n, base_case=True):
    """Odd-even merge network; base_case=False reproduces the published 10-round demo schedule."""
    size = 1 << (n - 1).bit_length()
    last, rounds = [0] * size, []

    def add(i, j):
        depth = max(last[i], last[j]) + 1
        while len(rounds) < depth:
            rounds.append([])
        rounds[depth - 1].append((i, j))
        last[i] = last[j] = depth

    def merge(lo, hi, step):
        if hi - lo > 2 * step:
            merge(lo, hi, 2 * step)
            merge(lo + step, hi, 2 * step)
            for i in range(lo + step, hi - step, 2 * step):
                add(i, i + step)
        else:
            if base_case:
                add(lo, lo + step)

    def sort(lo, hi):
        if hi - lo > 1:
            mid = (lo + hi) // 2
            sort(lo, mid)
            sort(mid, hi)
            merge(lo, hi, 1)

    sort(0, size)
    return [[(i, j) for i, j in row if j < n] for row in rounds]


def evaluation_rounds(n):
    """The exact schedule used by the published evaluation demo: 10 rounds / 107 pairs for n=30."""
    return batcher_rounds(n, base_case=False)


def rerank(model, candidates, states, texts, batch_size=4, progress=None):
    """Reorder top-K without seeing targets. Average both A/B orientations."""
    ranked = np.asarray(candidates).copy()
    trace = []
    for depth, pairs in enumerate(batcher_rounds(ranked.shape[1])):
        requests, positions = [], []
        for u, row in enumerate(ranked):
            for i, j in pairs:
                a, b = int(row[i]), int(row[j])
                requests.extend([(states[u], texts[a], texts[b]), (states[u], texts[b], texts[a])])
                positions.append((u, i, j, a, b))
        values = model.probabilities(requests, batch_size)
        for (u, i, j, a, b), p_ab, p_ba in zip(positions, values[::2], values[1::2]):
            probability = float(.5 + (p_ab - p_ba) / 2)
            if probability < .5:
                ranked[u, i], ranked[u, j] = b, a
            trace.append({"round": depth + 1, "row": u, "a": a, "b": b,
                          "p_a_ab": float(p_ab), "p_b_ba": float(p_ba), "p_a": probability})
        if progress:
            progress(depth + 1, len(positions))
    return ranked, trace
