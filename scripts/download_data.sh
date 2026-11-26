#!/usr/bin/env bash
# 下载 Amazon Reviews 2023 · Movies_and_TV 的官方 5-core 划分。
# 用法：
#   ./scripts/download_data.sh               # 训练/验证/测试 CSV（约 413 MB）
#   ./scripts/download_data.sh --with-text   # 追加商品元数据（约 1.2 GB）
set -euo pipefail

cd "$(dirname "$0")/.."

BASE="https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"
RAW="data/raw/amazon23"
mkdir -p "$RAW"

fetch() {
    local url="$1" out="$2"
    if [[ -s "$out" ]]; then
        echo "skip  $out"
        return
    fi
    echo "get   $out"
    curl -fL --retry 3 --retry-delay 3 -C - "$url" -o "$out"
}

for split in train valid test; do
    fetch "$BASE/benchmark/5core/last_out/Movies_and_TV.$split.csv" \
          "$RAW/Movies_and_TV.$split.csv"
done

if [[ "${1:-}" == "--with-text" ]]; then
    fetch "$BASE/raw/meta_categories/meta_Movies_and_TV.jsonl" \
          "$RAW/meta_Movies_and_TV.jsonl"
    cat <<'EOF'

元数据已下载。生成商品文本：

  uv run python scripts/prepare_data.py
  uv run python scripts/sample_reviews.py
  uv run python scripts/build_item_text.py
EOF
fi

echo "done -> $RAW"