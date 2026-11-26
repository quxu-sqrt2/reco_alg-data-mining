"""把原始 CSV 转成预处理后的 npz。

用法：
    python scripts/prepare_data.py
    python scripts/prepare_data.py --raw data/raw/amazon23 --out data/processed
"""

from __future__ import annotations

import argparse

from recommender.data import build_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/amazon23")
    parser.add_argument("--out", default="data/processed")
    args = parser.parse_args()
    target = build_dataset(args.raw, args.out)
    print(f"written: {target}")


if __name__ == "__main__":
    main()
