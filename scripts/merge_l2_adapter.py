"""合并 L2 LoRA adapter 到基座模型，产出可独立部署的推理模型目录。

做法：按服务端同款方式加载完整多模态检查点（config.architectures[0]），
对其中的文本塔（model.language_model，即训练时的 Qwen3_5TextModel）做
peft merge_and_unload（原地生效），再整体保存——键结构/配置与基座完全一致，
startlux_decision 服务加载无需任何改动。

用 startlux_service 的 venv 运行（依赖 torch + transformers + peft）：

    ../reco_alg-data-mining/startlux_service/.venv/bin/python \
        scripts/merge_l2_adapter.py \
        --adapter outputs/release/pairwise-l2-adapter/adapter_ep0 \
        --out /data/AI/StartLux-Decision-0.8B-goodreads-s3

合并正确性：对 adapter 第一个目标模块手工核对 W + B@A·(alpha/r)（CPU 逐元素）。
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

T0 = time.perf_counter()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/data/AI/StartLux-Decision-0.8B")
    ap.add_argument("--adapter", default="outputs/release/pairwise-l2-adapter/adapter_ep0")
    ap.add_argument("--out", default="/data/AI/StartLux-Decision-0.8B-goodreads-s3")
    args = ap.parse_args()
    out = Path(args.out)
    skip_merge = (out / "model.safetensors").exists() or list(out.glob("model-*.safetensors"))
    if skip_merge:
        print(f"已存在，仅做正确性核对：{out}", flush=True)

    import torch
    import transformers
    from peft import PeftModel

    if not skip_merge:
        print(f"加载完整基座 {args.base}（CPU bf16）…", flush=True)
        config = transformers.AutoConfig.from_pretrained(args.base)
        cls = getattr(transformers, config.architectures[0])
        full = cls.from_pretrained(args.base, dtype=torch.bfloat16, device_map={"": "cpu"})
        text = getattr(full.model, "language_model", full.model)
        print(f"完整模型 {sum(p.numel() for p in full.parameters()) / 1e9:.2f}B 参数；"
              f"文本塔 {type(text).__name__}；合并 adapter… {time.perf_counter() - T0:.0f}s",
              flush=True)
        merged_text = PeftModel.from_pretrained(text, args.adapter).merge_and_unload()
        assert merged_text is text or merged_text is not None  # 原地合并到 full 的参数上

        out.mkdir(parents=True, exist_ok=True)
        full.save_pretrained(out, safe_serialization=True)
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(args.base).save_pretrained(out)
        for extra in ("decision_config.json", "generation_config.json"):
            src = Path(args.base) / extra
            if src.exists() and not (out / extra).exists():
                shutil.copy2(src, out / extra)
        print(f"已保存 {out} {time.perf_counter() - T0:.0f}s", flush=True)

    # ---- 正确性抽查：W_merged ?= W_base + B@A·(alpha/r)（逐元素）----
    from safetensors import safe_open
    cfg = json.loads((Path(args.adapter) / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    with safe_open(Path(args.adapter) / "adapter_model.safetensors", "pt") as f:
        a_key = next(k for k in f.keys() if k.endswith("lora_A.weight"))
        prefix = a_key[: -len("lora_A.weight")]
        A = f.get_tensor(a_key).float()
        B = f.get_tensor(prefix + "lora_B.weight").float()
    rel_key = prefix.replace("base_model.model.", "").rstrip(".")  # layers.0.linear_attn.in_proj_qkv
    full_key = f"model.language_model.{rel_key}.weight"         # 完整检查点键

    def read_sharded(root, key):
        root = Path(root)
        single = root / "model.safetensors"
        if single.exists():
            with safe_open(single, "pt") as f:
                return f.get_tensor(key).float()
        idx = json.loads((root / "model.safetensors.index.json").read_text())
        with safe_open(root / idx["weight_map"][key], "pt") as f:
            return f.get_tensor(key).float()

    W0 = read_sharded(args.base, full_key)
    W1 = read_sharded(out, full_key)
    # bf16 存储舍入：公式结果也量化到 bf16 再比，阈值放宽到 1e-2 相对
    expect = (W0 + B @ A * scale).bfloat16().float()
    diff = (W1 - expect).abs().max().item()
    moved = (W1 - W0).abs().max().item()
    rel = diff / expect.abs().max().clamp_min(1e-8).item()
    print(f"抽查 {full_key}: max|merged-base|={moved:.3e}（应>0） "
          f"max|merged-公式|={diff:.3e} 相对={rel:.3e}", flush=True)
    if not (moved > 0 and rel < 1e-2):
        raise SystemExit("合并结果与手工 LoRA 公式不符，勿部署")
    print(f"OK done {time.perf_counter() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
