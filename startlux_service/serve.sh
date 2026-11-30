#!/usr/bin/env bash
# Start the decision service. Override with STARTLUX_MODEL / HOST / PORT.
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python -m startlux_decision.server_batched \
    --model "${STARTLUX_MODEL:-/data/AI/StartLux-Decision-0.8B}" \
    --host "${HOST:-127.0.0.1}" \
    --port "${PORT:-18090}" \
    --no-images "$@"