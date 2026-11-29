"""Run real local L2 on the existing offline cases, preserving each page's CSS."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_goodreads_weights_demo import build_payload
from download_goodreads_weights import sha256
from recommender.goodreads import build_eval, load_goodreads
from recommender.ranking import catalog_eval
from recommender.sampled import candidate_matrix

MODEL = "Graph+Text-L2"
PROCESSED = Path("data/processed_goodreads")


def prepare(protocol, data):
    root = Path("outputs/benchmark_v1_graph_six" if protocol == "1" else "outputs/benchmark_v2")
    payload = build_payload(root, PROCESSED, protocol)
    parent = payload["default_right"]
    indices = np.array([c["source_index"] for c in payload["cases"]])
    users = np.array([c["user_id"] for c in payload["cases"]])
    if protocol == "1":
        from run_goodreads_sampled_benchmark import score_candidates
        report = json.loads((root / "results.json").read_text(encoding="utf-8"))
        ev = build_eval(data, n_users_cap=6000, **report["provenance"]["sampling"])
        np.testing.assert_array_equal(ev["users"][indices], users)
        rows = [ev["items"][ev["indptr"][i]:ev["indptr"][i + 1]] for i in indices]
        small = {**ev, "users": users, "items": np.concatenate(rows), "split": "test",
                 "indptr": np.r_[0, np.cumsum([len(r) for r in rows])]}
        runs = {}
        for name in report["selection"]["ensemble_runs"]:
            with np.load(Path("outputs/graph_runs") / name / "factors.npz") as f:
                runs[name] = (f["users"], f["items"])
        # Only the ensemble parent is needed. No held-out target reaches scoring.
        scoring = {k: small[k] for k in ("users", "items", "indptr", "split")}
        with np.load(PROCESSED / "aspect_features.npz") as f:
            features = {k: f[k] for k in ("weights", "pos", "neg")}
        scores = score_candidates(data, features, runs, scoring, batch_size=12)
        config = report["selection"][parent]
        values = (np.mean([scores[n] for n in runs], axis=0)
                  + config["cf_weight"] * scores["ItemCF-positive"] + config["beta"] * scores["Aspect"])
        items, valid = candidate_matrix(small)
        order = np.lexsort((items, -np.where(valid, values, -np.inf)), axis=1)[:, :30]
        candidates = np.take_along_axis(items, order, axis=1)
        positives = [[int(ev["test_items"][i])] for i in indices]
        negatives = [r[-1-int(ev["neg_len"][i]):-1].tolist() for i, r in zip(indices, rows)]
    else:
        ev = catalog_eval(data, "test", cap=6000)
        np.testing.assert_array_equal(ev["users"][indices], users)
        with np.load(root / "recommendations.npz") as f:
            candidates = f[parent][indices, :30]
        positives = [ev["positive"][i].indices.tolist() for i in indices]
        negatives = [ev["negative"][i].indices.tolist() for i in indices]
    for case, row in zip(payload["cases"], candidates):
        assert [b["id"] for b in case["books"][parent]] == row[:10].tolist(), "L1 replay differs"
    return payload, candidates, positives, negatives


def personal_metrics(row, positive, negative):
    top = list(map(int, row[:10]))
    discounts = 1 / np.log2(np.arange(2, 12))
    hits = np.isin(top, positive)
    return {"ndcg@10": float((hits * discounts).sum() / discounts[:min(10, len(positive))].sum()),
            "recall@10": float(hits.sum() / len(positive)),
            "observed-low-hit@10": float(np.isin(top, negative).sum() / 10)}


def publish(payload, ranked, positives, negatives, evidence, titles, provenance):
    parent = payload["default_right"]
    for case, row, positive, negative in zip(payload["cases"], ranked, positives, negatives):
        case["metrics"][MODEL] = personal_metrics(row, positive, negative)
        case["books"][MODEL] = [{"id": int(i), "title": titles[int(i)],
                                  "relevant": int(i) in positive, "low": int(i) in negative,
                                  "evidence": evidence.get(int(i), "")} for i in row[:10]]
    means = {name: {key: float(np.mean([c["metrics"][name][key] for c in payload["cases"]]))
                    for key in ("ndcg@10", "recall@10", "observed-low-hit@10")}
             for name in payload["models"] + [MODEL]}
    payload["models"].append(MODEL)
    payload["results"][MODEL] = {**means[MODEL], "users": len(ranked), "scope": "demo cases"}
    payload["l2"] = {"model": MODEL, "parent": parent, "users": len(ranked),
                     "case_results": means, "provenance": provenance}
    filename = "weights" if payload["protocol_id"] == "1" else "catalog"
    target = Path(f"demo_goodreads/{filename}.html")
    html = target.read_text(encoding="utf-8")
    # Keep the user-edited layout and styling outside DATA/tag insertion.
    encoded = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html, count = re.subn(r"const DATA=.*?;\s*(?=const \$)", lambda _: "const DATA=" + encoded + ";\n", html, flags=re.S)
    assert count == 1
    if 'src="l2.js"' not in html:
        html = html.replace("</body>", '<script src="l2.js"></script></body>')
    target.write_text(html, encoding="utf-8")
    target.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built {target}: L1={means[parent]['ndcg@10']:.5f}, L2={means[MODEL]['ndcg@10']:.5f}, {len(ranked)} cases", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="outputs/models/StartLux-Decision-0.8B")
    ap.add_argument("--adapter", default="outputs/pairwise_l2/adapter_ep0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--reuse", action="store_true", help="Use verified cached inference results")
    args = ap.parse_args()
    start = time.perf_counter()
    data = load_goodreads(PROCESSED / "goodreads.npz")
    tasks = [prepare(p, data) for p in ("1", "2")]
    books = (PROCESSED / "books.txt").read_text(encoding="utf-8").split()
    raw_titles = json.loads((PROCESSED / "book_titles.json").read_text(encoding="utf-8"))
    titles = {i: raw_titles.get(b, f"Book #{b}") for i, b in enumerate(books)}
    users = {c["user_id"] for payload, *_ in tasks for c in payload["cases"]}
    wanted = {int(i) for _, cand, *_ in tasks for i in cand.ravel()}
    evidence = {}
    with (PROCESSED / "reviews_train.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            rec = json.loads(line)
            if rec["b"] in wanted and rec["b"] not in evidence:
                evidence[rec["b"]] = rec["text"][:260]
            if len(evidence) == len(wanted):
                break
    texts = {i: titles[i] + ("\nA training-period reader's review: " + evidence[i][:200] if i in evidence else "") for i in wanted}
    states = {}
    train = data["train"]
    for u in users:
        idx = np.flatnonzero(train["user"] == u)
        idx = idx[np.argsort(train["timestamp"][idx], kind="stable")][-12:]
        states[u] = "The reader's training-period ratings:\n" + "\n".join(
            f"{float(train['rating'][i]):g}/5: {titles[int(train['item'][i])]}" for i in idx)
    provenance = {"base": "StartLuxAI/StartLux-Decision-0.8B",
                  "base_sha256": sha256(Path(args.base) / "model-00001-of-00001.safetensors"),
                  "adapter_sha256": sha256(Path(args.adapter) / "adapter_model.safetensors"),
                  "data_sha256": sha256(PROCESSED / "goodreads.npz"),
                  "topk": 30, "ranking": "Batcher network; average both A/B orders; ties keep current order",
                  "inputs": "last 12 train ratings/titles + title and <=200 chars of one train review; no generated profiles",
                  "scope": "Existing fixed demo cases only, not the full-test L2 benchmark"}
    import hashlib
    frozen_inputs = {"states": states, "texts": texts,
                     "candidates": [cand.tolist() for _, cand, *_ in tasks], "provenance": provenance}
    digest = hashlib.sha256(json.dumps(frozen_inputs, sort_keys=True).encode()).hexdigest()
    cache = Path("outputs/l2_demo_inference.json")
    if args.reuse:
        inference = json.loads(cache.read_text(encoding="utf-8"))
        assert inference["input_sha256"] == digest, "Cached inputs do not match"
    else:
        from goodreads_l2_inference import PairwiseL2, rerank, batcher_rounds
        model = PairwiseL2(args.base, args.adapter)
        print("Base + LoRA loaded on CUDA", flush=True)
        inference = {"input_sha256": digest, "provenance": provenance, "protocols": {}}
        for payload, candidates, *_ in tasks:
            p = payload["protocol_id"]
            states_list = [states[c["user_id"]] for c in payload["cases"]]
            rounds = len(batcher_rounds(candidates.shape[1]))
            ranked, trace = rerank(model, candidates, states_list, texts, args.batch_size,
                                  lambda depth, n: print(f"v{p} round {depth}/{rounds}: {n} comparisons; {time.perf_counter()-start:.0f}s", flush=True))
            for before, after in zip(candidates, ranked):
                np.testing.assert_array_equal(np.sort(before), np.sort(after))
            inference["protocols"][p] = {"ranked": ranked.tolist(), "trace": trace}
            cache.write_text(json.dumps(inference, indent=2), encoding="utf-8")
    for payload, candidates, positives, negatives in tasks:
        for case, row, pos, neg in zip(payload["cases"], candidates, positives, negatives):
            expected = personal_metrics(row, pos, neg)
            for k, value in expected.items():
                np.testing.assert_allclose(value, case["metrics"][payload["default_right"]][k])
        ranked = inference["protocols"][payload["protocol_id"]]["ranked"]
        publish(payload, ranked, positives, negatives, evidence, titles, provenance)
    Path("docs/l2_demo_provenance.json").write_text(json.dumps({"input_sha256": digest, **provenance}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
