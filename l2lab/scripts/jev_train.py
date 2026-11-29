"""LoRA 微调 StartLux-Decision-0.8B 做 Jev-style Choice 重排。

训练样本 = 25 选项 choice 问题（jev_data.py）。损失 = 正确选项字母的 softmax CE
+ 0.1×Brier（对齐 jev-recommend）。字母 logits 从 last prompt position 的
output-head 字母行读出（与官方推理一致）。

运行（startlux venv，需 startlux_decision 可导入）：
    cd startlux_service
    .venv/bin/python ../../reco-recall/scripts/jev_train.py \
        --data ../../reco-recall/outputs/jev_train.jsonl --epochs 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from startlux_decision import jevfmt as J
from transformers import AutoTokenizer


def load_text_model(path, device, load_4bit=False):
    """文本-only 加载（多模态基座跳过视觉塔，省显存）。

    ForConditionalGeneration → 对应的 ForCausalLM；否则用 startlux load_model。
    load_4bit=True 时用 bitsandbytes 4-bit 量化基座（QLoRA），大幅省显存。"""
    import transformers
    config = transformers.AutoConfig.from_pretrained(path)
    arch = config.architectures[0]
    if "ConditionalGeneration" in arch:
        text_arch = arch.replace("ConditionalGeneration", "CausalLM")
        cls = getattr(transformers, text_arch, None)
        if cls is not None:
            kw = {}
            if load_4bit:
                kw["quantization_config"] = transformers.BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
            else:
                kw["dtype"] = torch.bfloat16
            model = cls.from_pretrained(path, device_map={"": device}, **kw)
            return model, getattr(model.model, "language_model", model.model)
    from startlux_decision.model import load_model
    return load_model(path, device)

T0 = time.perf_counter()
MODEL_PATH = os.environ.get("JEV_MODEL_PATH", "/data/AI/StartLux-Decision-0.8B")


def pretokenize(data_file, tok, max_samples, cache, max_len=4096):
    if cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        print(f"加载预分词缓存 {cache}: {len(z['ids'])} 样本", flush=True)
        return list(z["ids"]), list(z["answers"]), list(z["nopts"])
    ids_all, ans_all, nopt_all = [], [], []
    with open(data_file, encoding="utf-8") as fh:
        for ln, line in enumerate(fh):
            if ln % 10000 == 0:
                print(f"  预分词 {ln} {time.perf_counter() - T0:.0f}s", flush=True)
            rec = json.loads(line)
            row = {"type": "choice", "state": rec["state"],
                   "instructions": rec["instructions"], "options": rec["options"]}
            try:
                ids, order = J.render_ids(row, tok, max_length=max_len)
            except ValueError:
                continue
            ids_all.append(ids)
            ans_all.append(int(rec["answer"]))
            nopt_all.append(len(rec["options"]))
            if len(ids_all) >= max_samples:
                break
    print(f"预分词 {len(ids_all)} 样本 {time.perf_counter() - T0:.0f}s", flush=True)
    if cache:
        np.savez(cache, ids=np.array(ids_all, dtype=object),
                 answers=np.array(ans_all), nopts=np.array(nopt_all))
    return ids_all, ans_all, nopt_all


def collate(batch_ids, pad_id):
    maxlen = max(len(x) for x in batch_ids)
    arr = np.full((len(batch_ids), maxlen), pad_id, dtype=np.int64)
    last = np.zeros(len(batch_ids), dtype=np.int64)
    for r, ids in enumerate(batch_ids):
        arr[r, : len(ids)] = ids
        last[r] = len(ids) - 1
    return torch.from_numpy(arr), torch.from_numpy(last)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", default="outputs/jev_train_tok.npz")
    ap.add_argument("--out", default="outputs/jev_lora")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-samples", type=int, default=1000000)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--val-data", default=None,
                    help="外部验证集 JSONL（按用户 hold-out 时的跨用户泛化测试）")
    ap.add_argument("--init-adapter", default=None,
                    help="阶段化训练：从已训 LoRA adapter 初始化（如随机负例→硬负例微调）")
    ap.add_argument("--brier-w", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--load-4bit", action="store_true",
                    help="QLoRA：4-bit 量化基座，大幅省显存")
    ap.add_argument("--full-ft", action="store_true",
                    help="全参微调（非 LoRA），学习率自动降为 lr×0.05")
    ap.add_argument("--max-len", type=int, default=4096,
                    help="prompt 最大 token 数，超过则丢弃（控制显存峰值）")
    args = ap.parse_args()
    if args.full_ft:
        args.lr = args.lr * 0.2  # 全参微调学习率 1e-4→2e-5

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        torch.distributed.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    rank = torch.distributed.get_rank() if world > 1 else 0
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    letters = J.check_tokenizer(tok)
    ids_all, ans_all, nopt_all = pretokenize(args.data, tok, args.max_samples,
                                             args.cache, max_len=args.max_len)
    val_ids, val_ans, val_nopt = [], [], []
    if args.val_data:
        val_ids, val_ans, val_nopt = pretokenize(
            args.val_data, tok, args.max_samples,
            args.cache.replace(".npz", "_val.npz"), max_len=args.max_len)

    # 划分 train/val
    n = len(ids_all)
    perm = np.random.default_rng(args.seed).permutation(n)
    n_val = int(n * args.val_frac)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    print(f"train={len(train_idx)} val={len(val_idx)}", flush=True)

    model, body = load_text_model(MODEL_PATH, device, load_4bit=args.load_4bit)
    head = model.get_output_embeddings().weight
    # head 与输入 embedding tied 且未被 peft 冻结：detach，避免反向穿过共享权重
    letter_rows = head.index_select(
        0, torch.tensor(letters, device=head.device)).float().detach()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if args.load_4bit:
        body = prepare_model_for_kbit_training(body)
    if not args.full_ft:
        lora_cfg = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj",
                            "in_proj_qkv", "in_proj_z", "out_proj"],
            task_type=None,
        )
        body = get_peft_model(body, lora_cfg)
        if args.init_adapter:
            body.load_adapter(args.init_adapter, adapter_name="default")
            print(f"从 {args.init_adapter} 初始化 LoRA 权重（阶段 2 微调）", flush=True)
        # 只训练 LoRA 参数（冻结含 tied embedding 在内的全部基础参数）
        for name, p in body.named_parameters():
            if "lora" not in name.lower():
                p.requires_grad = False
    if args.full_ft:
        # 全参微调：embedding(tied head) 除外全部解冻，学习率需大幅降低
        for name, p in body.named_parameters():
            p.requires_grad = "embed_tokens" not in name
    n_train = sum(p.numel() for p in body.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in body.parameters())
    print(f"trainable params: {n_train:,} || all params: {n_all:,} "
          f"|| trainable%: {100 * n_train / n_all:.4f}")
    body.train()
    if args.grad_ckpt:
        body.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if world > 1:
        body = torch.nn.parallel.DistributedDataParallel(
            body, device_ids=[local_rank])
        print(f"DDP: world={world} rank={rank} device={device}", flush=True)

    opt = torch.optim.AdamW(body.parameters(), lr=args.lr, weight_decay=0.0,
                            betas=(0.9, 0.95))
    pad_id = tok.pad_token_id

    # 长度分桶减少 padding
    train_sorted = sorted(train_idx, key=lambda i: len(ids_all[i]))
    batches = [train_sorted[i: i + args.batch]
               for i in range(0, len(train_sorted), args.batch)]

    def letter_logits(batch_ids):
        arr, last = collate(batch_ids, pad_id)
        arr, last = arr.to(device), last.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = body(input_ids=arr, use_cache=False,
                          return_dict=True).last_hidden_state
        h = hidden[torch.arange(arr.shape[0], device=device), last].float()
        return h @ letter_rows.T  # (B, 26)

    @torch.no_grad()
    def evaluate(idxs):
        body.eval()
        correct, tot, ce_sum = 0, 0, 0.0
        for i in range(0, len(idxs), args.batch * 2):
            chunk = idxs[i: i + args.batch * 2]
            logits = letter_logits([ids_all[j] for j in chunk])  # (B, 26)
            for r, j in enumerate(chunk):
                k = nopt_all[j]
                lg = logits[r, :k]
                p = torch.softmax(lg, dim=-1)
                pred = int(p.argmax())
                correct += int(pred == ans_all[j])
                ce_sum += float(-torch.log(p[ans_all[j]] + 1e-12))
                tot += 1
        body.train()
        if tot == 0:
            return 0.0, 0.0
        return correct / tot, ce_sum / tot

    step = 0
    for epoch in range(args.epochs):
        rng = np.random.default_rng(args.seed + epoch)
        order = rng.permutation(len(batches))
        order = order[rank::world]  # DDP：各 rank 取互补 batch 子集，梯度自动平均
        running = 0.0
        for bi in order:
            chunk = batches[bi]
            logits = letter_logits([ids_all[j] for j in chunk])
            loss = 0.0
            for r, j in enumerate(chunk):
                k = nopt_all[j]
                lg = logits[r, :k]
                logp = torch.log_softmax(lg, dim=-1)
                ce = -logp[ans_all[j]]
                p = torch.softmax(lg, dim=-1)
                target = torch.zeros(k, device=device)
                target[ans_all[j]] = 1.0
                brier = ((p - target) ** 2).sum()
                loss = loss + ce + args.brier_w * brier
            loss = loss / len(chunk) / args.accum
            loss.backward()
            running += float(loss) * args.accum
            if (step + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(body.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            step += 1
            if step % 200 == 0:
                va_acc, va_ce = evaluate(val_idx[:1000])
                if rank == 0:
                    print(f"epoch {epoch} step {step}/{len(batches)} "
                          f"loss={running / 200:.4f} val_acc={va_acc:.4f} val_ce={va_ce:.4f} "
                          f"{time.perf_counter() - T0:.0f}s", flush=True)
                running = 0.0
        # 每个 epoch 末保存 adapter（供中途评估/续训）
        ep_dir = Path(args.out) / f"adapter_ep{epoch}"
        if rank == 0:
            inner = body.module if world > 1 else body
            inner.save_pretrained(ep_dir)
        va_acc, va_ce = evaluate(val_idx)
        if rank == 0:
            print(f"[epoch {epoch} 完成] val_acc={va_acc:.4f} val_ce={va_ce:.4f} "
                  f"adapter={ep_dir} {time.perf_counter() - T0:.0f}s", flush=True)

    # 保存 LoRA adapter（rank 0）
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        inner = body.module if world > 1 else body
        inner.save_pretrained(out / "adapter")
    if args.load_4bit:
        # 4-bit 基座不直接合并保存（有损）；用 jev_merge.py 以 bf16 基座合并出最终模型
        if rank == 0:
            print("QLoRA：adapter 已保存，请用 jev_merge.py 以 bf16 基座合并出最终模型", flush=True)
        return
    if rank == 0:
        print("合并 LoRA 并保存完整模型...", flush=True)
        inner = body.module if world > 1 else body
        merged = inner.merge_and_unload()
        final_dir = out / "merged"
        model.save_pretrained(final_dir)
        tok.save_pretrained(final_dir)
        import shutil
        src_cfg = os.path.join(MODEL_PATH, "decision_config.json")
        if os.path.exists(src_cfg):
            shutil.copy(src_cfg, final_dir / "decision_config.json")
    va_acc, va_ce = evaluate(val_idx)
    if rank == 0:
        print(f"最终 val_acc={va_acc:.4f} val_ce={va_ce:.4f}", flush=True)
        print(f"saved: {out / 'merged'} {time.perf_counter() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
