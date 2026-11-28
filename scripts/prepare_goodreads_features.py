"""Cache train-only aspect features; reject stale or mismatched review versions."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recommender.aspects import ASPECTS, extract
from recommender.goodreads import load_goodreads, n_items, n_users


def main():
    root = Path("data/processed_goodreads")
    data = load_goodreads(str(root / "goodreads.npz"))
    nu, ni = n_users(data), n_items(data)
    tr = data["train"]
    versions = {int(u) * ni + int(b): (int(t), float(r)) for u, b, t, r in
                zip(tr["user"], tr["item"], tr["timestamp"], tr["rating"])}
    mentions = np.zeros((nu, len(ASPECTS)), np.float32)
    signed = np.zeros_like(mentions)
    pos = np.zeros((ni, len(ASPECTS)), np.float32)
    neg = np.zeros_like(pos)
    kept = rejected = 0
    keys = list(ASPECTS)
    for line in (root / "reviews_train.jsonl").open(encoding="utf-8"):
        rec = json.loads(line)
        u, b = rec["u"], rec["b"]
        version = versions.get(u * ni + b)
        stamp = int(datetime.strptime(rec["date_updated"], "%a %b %d %H:%M:%S %z %Y").timestamp())
        if version != (stamp, float(rec["rating"])):
            rejected += 1
            continue
        for aspect, value in extract(rec["text"], rec["rating"]).items():
            j = keys.index(aspect)
            mentions[u, j] += 1
            signed[u, j] += np.sign(value)
            pos[b, j] += value > 0
            neg[b, j] += value < 0
        kept += 1
    weights = np.log1p(mentions)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1)
    np.savez_compressed(root / "aspect_features.npz", weights=weights, signed=signed,
                        mentions=mentions, pos=pos, neg=neg)
    (root / "aspect_features_audit.json").write_text(json.dumps({
        "accepted_reviews": kept, "rejected_version_mismatch": rejected,
        "source": "train interactions only, exact timestamp and rating match",
    }, indent=2), encoding="utf-8")
    print(f"accepted={kept}, rejected={rejected}", flush=True)


if __name__ == "__main__":
    main()
