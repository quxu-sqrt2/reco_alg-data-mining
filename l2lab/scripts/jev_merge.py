"""把 LoRA adapter 合并进基座并保存为 StartLuxDecision 兼容目录。

    PYTHONPATH=$PWD .venv/bin/python ../../reco-recall/scripts/jev_merge.py \
        --adapter outputs/jev_lora/adapter_ep0 --out outputs/jev_lora/merged_ep0
"""
from __future__ import annotations

import argparse
import os
import shutil

from transformers import AutoTokenizer

from jev_train import load_text_model

MODEL_PATH = os.environ.get("JEV_MODEL_PATH", "/data/AI/StartLux-Decision-0.8B")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, body = load_text_model(MODEL_PATH, "cuda")
    from peft import PeftModel
    body = PeftModel.from_pretrained(body, args.adapter)
    merged = body.merge_and_unload()
    model.save_pretrained(args.out)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    tok.save_pretrained(args.out)
    src_cfg = os.path.join(MODEL_PATH, "decision_config.json")
    if os.path.exists(src_cfg):
        shutil.copy(src_cfg, os.path.join(args.out, "decision_config.json"))
    else:
        # 基座模型（如 Qwen3.5-4B）无 decision_config：从 tokenizer 生成
        from startlux_decision import jevfmt as J
        letters = J.check_tokenizer(tok)
        cfg = {
            "format": "StartLux-Decision-v1",
            "letter_token_ids": [int(x) for x in letters],
            "temperature_by_type": {"noul": 1.0, "choice": 1.0, "score": 1.0},
            "max_options_per_pass": 26,
            "wide_choice": {"group": 25, "keep": 3, "residual": 0.001},
        }
        import json
        with open(os.path.join(args.out, "decision_config.json"), "w") as fh:
            json.dump(cfg, fh, indent=2)
        print("生成 decision_config.json（基座无此文件）")
    print(f"saved merged model: {args.out}")


if __name__ == "__main__":
    main()
