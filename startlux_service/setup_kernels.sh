#!/usr/bin/env bash
# Fetch the prebuilt causal-conv1d wheel that matches torch 2.10 / cu128 / cp313.
# GitHub direct may time out; override the mirror with GITHUB_MIRROR=...
set -euo pipefail
cd "$(dirname "$0")"

WHEEL="causal_conv1d-1.7.0+cu12torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
URL="https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/${WHEEL//+/%2B}"
MIRROR="${GITHUB_MIRROR:-https://ghfast.top/}"

mkdir -p vendor
if [[ -s "vendor/$WHEEL" ]]; then
    echo "already present: vendor/$WHEEL"
else
    echo "downloading causal-conv1d via $MIRROR"
    curl -fL --retry 3 --max-time 900 "${MIRROR}${URL}" -o "vendor/$WHEEL"
fi

uv sync
uv run python -m startlux_decision.check /data/AI/StartLux-Decision-0.8B