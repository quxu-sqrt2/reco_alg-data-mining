#!/bin/bash
# Start the complete local demo: L2 decision engine + static interactive bookstore.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${L2_PYTHON:-$ROOT/startlux_service/.venv/bin/python}"
MODEL="${L2_MODEL:-/data/AI/StartLux-Decision-0.8B-goodreads-s3}"
L2_PORT="${L2_PORT:-18090}"
WEB_PORT="${WEB_PORT:-8901}"

if [[ ! -x "$PYTHON" ]]; then
  printf 'L2 Python environment is missing. Run: bash %s/startlux_service/setup_kernels.sh\n' "$ROOT" >&2
  exit 1
fi
if [[ ! -f "$MODEL/model.safetensors" ]]; then
  printf 'Merged L2 model is missing at %s. See docs/L2_SERVICE.md for weight preparation.\n' "$MODEL" >&2
  exit 1
fi

# An empty key is intentional for a loopback-only demo. Set L2_API_KEY to enable auth
# and enter the same value in the page's model settings.
"$PYTHON" "$ROOT/scripts/serve_l2_engine.py" \
  --service-dir "$ROOT/startlux_service" \
  --model "$MODEL" \
  --host 127.0.0.1 \
  --port "$L2_PORT" \
  --api-key "${L2_API_KEY:-}" &
L2_PID=$!
trap 'kill "$L2_PID" 2>/dev/null || true' EXIT INT TERM

printf 'Bookstore: http://127.0.0.1:%s/home.html\n' "$WEB_PORT"
printf 'L2 engine: http://127.0.0.1:%s/health\n' "$L2_PORT"
python3 -m http.server "$WEB_PORT" --bind 127.0.0.1 --directory "$ROOT/demo_goodreads"
