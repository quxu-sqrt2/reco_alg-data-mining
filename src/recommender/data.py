"""把 Amazon Reviews 2023 的 benchmark CSV 转成 numpy 数组。

原始文件（`benchmark/5core/last_out/Movies_and_TV.{train,valid,test}.csv`）是
官方 5-core + leave-one-out 划分，字段为 user_id, parent_asin, rating, timestamp。
用户和商品在三个文件里统一编号，编号表一并落盘，方便之后按用户拼接评论。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SPLITS = ("train", "valid", "test")
COLUMNS = ("user", "item", "rating", "timestamp")


def _read_split(path: Path, users: dict, items: dict) -> dict[str, np.ndarray]:
    user_idx, item_idx, ratings, stamps = [], [], [], []
    with open(path, encoding="utf-8", newline="") as fh:
        header = fh.readline()
        if not header.startswith("user_id,parent_asin,rating"):
            raise ValueError(f"意外的表头：{header[:80]!r}（{path}）")
        for line in fh:
            user, item, rating, stamp = line.rstrip("\n").split(",")
            user_idx.append(users.setdefault(user, len(users)))
            item_idx.append(items.setdefault(item, len(items)))
            ratings.append(float(rating))
            stamps.append(int(stamp))
    return {
        "user": np.asarray(user_idx, dtype=np.int32),
        "item": np.asarray(item_idx, dtype=np.int32),
        "rating": np.asarray(ratings, dtype=np.float32),
        "timestamp": np.asarray(stamps, dtype=np.int64),
    }


def build_dataset(raw_dir: str | Path, out_dir: str | Path) -> Path:
    """读取三份 CSV，统一编号后存成 npz + 两张编号表。"""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    users: dict[str, int] = {}
    items: dict[str, int] = {}
    arrays: dict[str, np.ndarray] = {}
    for split in SPLITS:
        columns = _read_split(raw_dir / f"Movies_and_TV.{split}.csv", users, items)
        for name in COLUMNS:
            arrays[f"{split}_{name}"] = columns[name]
    target = out_dir / "amazon23_movies.npz"
    np.savez(target, **arrays)
    (out_dir / "users.txt").write_text("\n".join(users) + "\n", encoding="utf-8")
    (out_dir / "items.txt").write_text("\n".join(items) + "\n", encoding="utf-8")
    return target


def load_dataset(processed_dir: str | Path) -> dict[str, dict[str, np.ndarray]]:
    processed_dir = Path(processed_dir)
    with np.load(processed_dir / "amazon23_movies.npz") as bundle:
        return {split: {name: bundle[f"{split}_{name}"] for name in COLUMNS} for split in SPLITS}


def _max_id(data, field: str) -> int:
    values = [int(data[split][field].max()) for split in SPLITS if len(data[split][field])]
    return max(values) if values else -1


def n_items(data) -> int:
    """三个划分里出现过的商品总数（编号从 0 连续）。"""
    return _max_id(data, "item") + 1


def n_users(data) -> int:
    return _max_id(data, "user") + 1
