"""给二代全库 demo（catalog.json）注入在线 L2 所需数据。

做四件事：
  1. 按训练历史书名把 12 个案例匹配回 user_id（demo JSON 原本不存 user_id）；
  2. 用本地图因子重算 GraphEns（6 模型 mean-z），top-30 作为 L2 的 L1 候选，
     并用 ItemCF-positive top-10 与现有案例逐一对拍验证管线一致；
  3. 注入每案例的 L2 候选（含画像文本、测试期命中/低分标记）、用户画像、
     GraphEns 列（top-10 + 每案例指标 + 全量结果行）；
  4. 注入顶层 l2 配置（base_url / api_key / 指令 / 档位 / 轮次消融表），
     并用 build_goodreads_weights_demo 的模板重渲染 catalog.html。

    PYTHONPATH=src:scripts python scripts/build_demo_l2_live.py --device cuda
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

T0 = time.perf_counter()
PROC = Path("data/processed_goodreads")
POOL = Path("outputs/profiles_pool")
RUNS = ["lgcn-d256x2", "lgcn-d128x3", "lgcn-d128x3-s2027", "lgcn-d128x3-s2028",
        "lgcn-d128x3-s2029", "lgcn-d128x3-s2030"]
INSTRUCTIONS = ("Based on the reader's taste profile, which of these two books would "
                "the reader enjoy more? Choose the one they'd like better.")


def load_titles(path, books_file):
    """item_idx → 书名。本地无 book_titles.json，用 extract_book_meta.py 的
    book_meta.json（同源自 books.json.gz 的原始标题）。"""
    meta = json.loads((PROC / "book_meta.json").read_text())
    return {int(k): (v.get("title") or f"书 #{k}") for k, v in meta.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--demo", default="demo_goodreads/catalog.json")
    ap.add_argument("--base-url", default="",
                    help="网关 base url。默认留空（不入库）：demo 面板首次填写后存 "
                         "localStorage；部署时如需预填可显式传入")
    ap.add_argument("--api-key", default="sk-mamba-out")
    args = ap.parse_args()

    from build_goodreads_weights_demo import render_html
    from recommender.goodreads import load_goodreads
    from recommender.ranking import catalog_eval, ranking_metrics, top_catalog
    from run_goodreads_benchmark import cf_scores, latent_scores, scaled

    demo_path = Path(args.demo)
    payload = json.loads(demo_path.read_text(encoding="utf-8"))
    cases = payload["cases"]
    data = load_goodreads(str(PROC / "goodreads.npz"))
    titles = load_titles(str(PROC / "book_titles.json"), str(PROC / "books.txt"))
    tr = data["train"]

    # ---- 1. 历史书名 → user_id ----
    def history_titles(u):
        rows = np.flatnonzero(tr["user"] == u)
        rows = rows[np.argsort(-tr["timestamp"][rows])]
        liked = [titles.get(int(tr["item"][i]), f"书 #{tr['item'][i]}")
                 for i in rows if tr["rating"][i] >= 4][:5]
        disliked = [titles.get(int(tr["item"][i]), f"书 #{tr['item'][i]}")
                    for i in rows if tr["rating"][i] <= 2][:4]
        return liked, disliked

    ev = catalog_eval(data, "test", cap=6000)
    eval_users = ev["users"]
    print(f"eval users={len(eval_users)} {time.perf_counter() - T0:.0f}s", flush=True)
    hist_cache = {}
    case_users = []
    for ci, case in enumerate(cases):
        want_like, want_dis = case["history"]["liked"], case["history"]["disliked"]
        match = []
        for u in eval_users:
            u = int(u)
            if u not in hist_cache:
                hist_cache[u] = history_titles(u)
            if hist_cache[u] == (want_like, want_dis):
                match.append(u)
        if len(match) != 1:
            raise SystemExit(f"案例 {ci} 历史匹配到 {len(match)} 个用户，无法唯一确定")
        case_users.append(match[0])
        print(f"  案例 {ci}（{case['kind']}）→ user {match[0]}", flush=True)
    rows12 = np.array([int(np.flatnonzero(eval_users == u)[0]) for u in case_users])
    ev12 = {"users": np.array(case_users), "seen": ev["seen"][rows12],
            "positive": ev["positive"][rows12], "negative": ev["negative"][rows12],
            "pool": ev["pool"], "split": "test", "n_items": ev["n_items"]}

    # ---- 2. 管线对拍：ItemCF-positive top-10 必须逐案一致 ----
    from recommender.ranking import interactions
    positive = interactions(data, 4)
    cf = cf_scores(positive, positive, np.array(case_users), args.device)
    if not isinstance(cf, np.ndarray):
        cf = cf.cpu().numpy()
    top_cf = top_catalog(cf, ev12, k=10, device=args.device)
    for ci, case in enumerate(cases):
        want = [b["id"] for b in case["books"]["ItemCF-positive"]]
        got = [int(x) for x in top_cf[ci] if x >= 0]
        assert got == want, f"案例 {ci} ItemCF top-10 不一致：{got} vs {want}"
    print(f"ItemCF 对拍通过（12/12 案例 top-10 逐位一致）{time.perf_counter() - T0:.0f}s",
          flush=True)

    # ---- 3. GraphEns top-30 + 每案例指标 ----
    ens = None
    for name in RUNS:
        z = np.load(f"outputs/graph_runs/{name}/factors.npz")
        s = latent_scores(z["users"], z["items"], np.array(case_users), args.device)
        if not isinstance(s, np.ndarray):
            s = s.cpu().numpy()
        s = scaled(s, ev12, args.device)
        if not isinstance(s, np.ndarray):
            s = s.cpu().numpy()
        ens = s.astype(np.float32) if ens is None else ens + s.astype(np.float32)
    ens /= len(RUNS)
    top30 = top_catalog(ens, ev12, k=30, device=args.device)
    m_all, pu = ranking_metrics(top_catalog(ens, ev12, k=200, device=args.device), ev12)
    ens_result = json.loads(Path("outputs/graph_ensemble_results.json").read_text())
    ens_test = ens_result["test"]["metrics"]["GraphEns(mean-z)"]
    print(f"GraphEns 12 用户 ndcg@10={m_all['ndcg@10']:.4f}（全量口径 "
          f"{ens_test['ndcg@10']:.5f}）{time.perf_counter() - T0:.0f}s", flush=True)

    # ---- 4. 注入 ----
    item_prof = json.loads((POOL / "item_profiles.json").read_text())
    user_prof = json.loads((POOL / "test_v2_user_profiles.json").read_text())
    payload["models"].append("GraphEns")
    payload["results"]["GraphEns"] = {k: ens_test[k] for k in
                                      ("ndcg@10", "recall@10", "observed-low-hit@10")
                                      if k in ens_test}
    # 评论证据：为 GraphEns top-10 新书补 evidence
    wanted = {int(x) for ci in range(len(cases)) for x in top30[ci, :10] if x >= 0}
    evidence = {}
    with open(PROC / "reviews_train.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["b"] in wanted and rec["b"] not in evidence:
                evidence[rec["b"]] = rec["text"][:260]
    test = data["test"]
    for ci, case in enumerate(cases):
        u = case_users[ci]
        high = set(test["item"][(test["user"] == u) & (test["rating"] >= 4)].tolist())
        low = set(test["item"][(test["user"] == u) & (test["rating"] <= 2)].tolist())
        case["books"]["GraphEns"] = [
            {"id": int(x), "title": titles.get(int(x), f"书 #{x}"),
             "relevant": int(x) in high, "low": int(x) in low,
             "evidence": evidence.get(int(x), "")}
            for x in top30[ci, :10] if x >= 0]
        case["metrics"]["GraphEns"] = {k: float(pu[k][ci]) for k in
                                       ("ndcg@10", "recall@10", "observed-low-hit@10")}
        case["l2"] = {
            "user_id": u,
            "n_pos": int(ev12["positive"][ci].getnnz()),
            "user_profile": user_prof.get(str(u), "A reader with varied tastes."),
            "candidates": [
                {"id": int(x), "title": titles.get(int(x), f"书 #{x}"),
                 "profile": item_prof.get(str(int(x)),
                                          titles.get(int(x), f"书 #{x}")),
                 "relevant": int(x) in high, "low": int(x) in low}
                for x in top30[ci] if x >= 0],
        }
    payload["l2"] = {
        "base_url": args.base_url,
        "api_key": args.api_key,
        "instructions": INSTRUCTIONS,
        "tiers": [{"rounds": 3, "label": "精简 · 3 轮", "note": "约 0.6s"},
                  {"rounds": 4, "label": "标准 · 4 轮", "note": "约 0.8s，76% 增益"},
                  {"rounds": 10, "label": "完整 · 10 轮", "note": "约 2s，全部增益"}],
        "table_rows": [
            {"label": "GraphEns + L2 · 3 轮（协议 v2 全量 6000 人）", "ndcg@10": 0.03663},
            {"label": "GraphEns + L2 · 4 轮（协议 v2 全量 6000 人）", "ndcg@10": 0.03724},
            {"label": "GraphEns + L2 · 10 轮（协议 v2 全量 6000 人）", "ndcg@10": 0.03704},
        ],
        "note": ("在线 L2：浏览器直连推理引擎，对 GraphEns top-30 跑 Batcher 排序网络"
                 "（K=30 共 107 对，轮次越少越快）。全量增益见实验表；"
                 "案例内 NDCG@10 为当前 30 候选范围实时计算。"),
    }
    demo_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path = demo_path.with_suffix(".html")
    html_path.write_text(render_html(payload), encoding="utf-8")
    print(f"注入完成：{demo_path} + {html_path} {time.perf_counter() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
