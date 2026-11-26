"""从用户自己写的评论里抽取关注的方面，再拿这些方面去匹配候选商品。

用户侧：他在评论里反复提"剧情""演技""节奏"的，就是他更在意的方面。
商品侧：某部电影的评论里，这些方面被夸得多还是被骂得多。

匹配分 = Σ_a 在意程度(u, a) × 口碑(x, a)

默认用词典规则抽取（不需要 API）。加 --backend llm 走大模型，需要环境变量
LLM_API_KEY 与 LLM_BASE_URL，抽取结果缓存到 data/processed/aspects_llm.json。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recommender.baselines import ItemCF  # noqa: E402
from recommender.data import load_dataset, n_items  # noqa: E402
from recommender.eval import build_eval_set  # noqa: E402
from recommender.metrics import ndcg_at_k  # noqa: E402
from recommender.models import WithTieBreak, _minmax  # noqa: E402

ASPECTS = {
    "剧情": ["plot", "story", "storyline", "narrative", "premise", "script",
             "screenplay", "writing", "twist", "predictable"],
    "演技": ["acting", "actor", "actress", "cast", "performance", "performances",
             "chemistry", "character", "characters"],
    "节奏": ["pacing", "paced", "pace", "slow", "fast", "boring", "drags",
             "dragged", "dull", "runtime", "length", "long"],
    "画面": ["visual", "visuals", "cinematography", "effects", "cgi", "scenery",
             "animation", "shots", "camera", "beautiful"],
    "配乐": ["music", "score", "soundtrack", "songs", "sound", "audio"],
    "结局": ["ending", "ends", "finale", "conclusion", "final", "climax"],
    "情感": ["emotional", "touching", "moving", "heartwarming", "cry", "tears",
             "funny", "hilarious", "laugh", "charming", "sweet"],
}
CUE_TO_ASPECT = {word: aspect for aspect, words in ASPECTS.items() for word in words}
POSITIVE = {"good", "great", "excellent", "amazing", "wonderful", "love", "loved",
            "best", "perfect", "brilliant", "enjoyable", "fun", "strong", "superb",
            "fantastic", "recommend", "well", "nice", "impressive", "solid", "gem"}
NEGATIVE = {"bad", "worse", "worst", "terrible", "awful", "boring", "dull", "poor",
            "weak", "annoying", "disappointing", "waste", "hate", "hated", "stupid",
            "lame", "predictable", "confusing", "messy", "flat", "generic"}
TOKEN = re.compile(r"[a-z']+")


def extract_lexicon(text: str, rating: float) -> dict[str, float]:
    """返回 {方面: 极性分}，极性取 ±6 词窗口内的褒贬词，窗口内没有就按星级。"""
    tokens = TOKEN.findall(text.lower())
    if not tokens:
        return {}
    fallback = 1.0 if rating >= 4 else (-1.0 if rating <= 2 else 0.0)
    out: dict[str, float] = {}
    for i, token in enumerate(tokens):
        aspect = CUE_TO_ASPECT.get(token)
        if aspect is None:
            continue
        window = tokens[max(0, i - 6) : i + 7]
        pos = sum(1 for w in window if w in POSITIVE)
        neg = sum(1 for w in window if w in NEGATIVE)
        if pos + neg:
            polarity = (pos - neg) / (pos + neg)
        elif fallback:
            polarity = fallback
        else:
            continue
        out[aspect] = out.get(aspect, 0.0) + polarity
    return out


def load_reviews(path: str):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                yield json.loads(line)
            except Exception:
                continue


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--reviews", default="data/raw/amazon23/reviews_sample.jsonl")
    parser.add_argument("--backend", default="lexicon", choices=["lexicon", "llm"])
    parser.add_argument("--cache-only", action="store_true",
                        help="LLM 模式下只用已有缓存，缺的按空处理（配合 label_reviews_llm.py）")
    parser.add_argument("--min-reviews", type=int, default=3)
    parser.add_argument("--betas", default="0.05,0.1,0.2,0.4")
    parser.add_argument("--out", default="outputs/review_experiment.md")
    args = parser.parse_args()

    t0 = time.time()
    data = load_dataset(args.processed)
    users = Path(args.processed, "users.txt").read_text(encoding="utf-8").split()
    items = Path(args.processed, "items.txt").read_text(encoding="utf-8").split()
    u2i = {u: k for k, u in enumerate(users)}
    i2i = {a: k for k, a in enumerate(items)}

    user_mentions = defaultdict(lambda: defaultdict(int))
    user_polarity = defaultdict(lambda: defaultdict(float))
    user_reviews = defaultdict(int)
    item_pos = defaultdict(lambda: defaultdict(int))
    item_neg = defaultdict(lambda: defaultdict(int))
    # 每条评论对商品口碑的贡献，用于在打分时剔除用户自己的那条（防泄漏）
    own_contribution = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    own_reviews = set()
    # 用户对某部片子的评论贡献的方面计数，用于把他自己对测试项的评论从画像里剔除
    user_item_counts = defaultdict(lambda: defaultdict(int))

    def accumulate(u, it, aspects) -> None:
        for aspect, polarity in aspects.items():
            if polarity == 0:
                continue
            if u is not None:
                user_mentions[u][aspect] += 1
                user_polarity[u][aspect] += polarity
                if it is not None:
                    user_item_counts[(u, it)][aspect] += 1
            if it is not None:
                if polarity > 0:
                    item_pos[it][aspect] += 1
                else:
                    item_neg[it][aspect] += 1
                if u is not None:
                    slot = own_contribution[(it, u)][aspect]
                    slot[0 if polarity > 0 else 1] += 1

    def records():
        for rec in load_reviews(args.reviews):
            u = u2i.get(rec.get("user_id"))
            it = i2i.get(rec.get("parent_asin"))
            rating = float(rec.get("rating") or 0)
            # 与 label_reviews_llm.py 保持完全一致，否则缓存键对不上
            text = f"{rec.get('title') or ''} {rec.get('text') or ''}".strip()[:600]
            if u is not None:
                user_reviews[u] += 1
                if it is not None and rating:
                    own_reviews.add((it, u))
            yield u, it, rating, text

    if args.backend == "lexicon":
        for u, it, rating, text in records():
            accumulate(u, it, extract_lexicon(text, rating))
    else:
        from recommender.llm import LLMClient, append_cache, extract_batch, key_of, load_cache

        cache_path = str(Path(args.processed, "aspects_llm.jsonl"))
        cache = load_cache(cache_path)
        print(f"缓存里有 {len(cache)} 条标注", flush=True)

        if args.cache_only:
            hit = 0
            for u, it, rating, text in records():
                aspects = cache.get(key_of(text))
                if aspects:
                    hit += 1
                accumulate(u, it, aspects or {})
            print(f"缓存命中 {hit} 条评论", flush=True)
        else:
            client = LLMClient()
            batch: list[tuple] = []

            def flush() -> None:
                todo = [row for row in batch if key_of(row[3]) not in cache]
                fresh: dict[str, dict] = {}
                for start in range(0, len(todo), 20):
                    chunk = todo[start : start + 20]
                    results = extract_batch(client, [row[3] for row in chunk])
                    for (u, it, rating, text), aspects in zip(chunk, results):
                        cache[key_of(text)] = aspects
                        fresh[key_of(text)] = aspects
                if fresh:
                    append_cache(cache_path, list(fresh.items()))
                for u, it, rating, text in batch:
                    accumulate(u, it, cache.get(key_of(text), {}))
                batch.clear()

            for row in records():
                batch.append(row)
                if len(batch) >= 20:
                    flush()
            if batch:
                flush()
            print(f"[{time.time()-t0:.0f}s] LLM 抽取完成，缓存 {len(cache)} 条", flush=True)

    print(f"[{time.time()-t0:.0f}s] 抽取完成：{len(user_reviews)} 个用户、{len(item_pos)} 个商品有方面信号", flush=True)

    # 用户在意程度：提及次数的 log 归一化
    care = {}
    for u, counts in user_mentions.items():
        vec = {a: np.log1p(c) for a, c in counts.items()}
        total = sum(vec.values()) or 1.0
        care[u] = {a: v / total for a, v in vec.items()}
    def quality(x: int, exclude_user: int) -> dict[str, float]:
        """商品 x 各方面口碑，剔除 exclude_user 自己写过的那条评论。"""
        vec = {}
        own = own_contribution.get((x, exclude_user))
        for aspect in ASPECTS:
            p, n = item_pos[x][aspect], item_neg[x][aspect]
            if own and aspect in own:
                p -= own[aspect][0]
                n -= own[aspect][1]
            if p + n:
                vec[aspect] = (p - n) / (p + n)
        return vec

    def care_of(u: int, exclude_item: int) -> dict[str, float]:
        """用户在意的方面，剔除他对 exclude_item（测试项）写的那条评论。"""
        own = user_item_counts.get((u, exclude_item)) or {}
        vec = {}
        for aspect, count in user_mentions.get(u, {}).items():
            effective = count - own.get(aspect, 0)
            if effective > 0:
                vec[aspect] = np.log1p(effective)
        total = sum(vec.values()) or 1.0
        return {a: v / total for a, v in vec.items()}

    def match(u: int, x: int, exclude_item: int) -> float:
        cu = care_of(u, exclude_item)
        if not cu:
            return 0.0
        qx = quality(x, u)
        if not qx:
            return 0.0
        return sum(w * qx.get(a, 0.0) for a, w in cu.items())

    ev = build_eval_set(data, n_users=None, seed=0, min_item_count=20)
    print(f"[{time.time()-t0:.0f}s] 候选集构建完成，用户 {len(ev['users'])}", flush=True)

    counts = np.bincount(data["train"]["item"], minlength=n_items(data)).astype(np.float64)
    base = WithTieBreak(ItemCF(data), counts)

    eligible = []
    for pos, user in enumerate(ev["users"]):
        u = int(user)
        if user_reviews.get(u, 0) >= args.min_reviews and care.get(u):
            eligible.append(pos)
    print(f"可用用户 {len(eligible)}（评论 ≥{args.min_reviews} 条且抽到方面）", flush=True)
    leaked = sum(1 for pos in eligible if (int(ev["test_items"][pos]), int(ev["users"][pos])) in own_reviews)
    print(f"其中测试项的评论原本被自己写过（已从口碑中剔除）{leaked} 人（{leaked/max(len(eligible),1):.1%}）", flush=True)

    betas = [float(b) for b in args.betas.split(",")]
    stats = {b: {"ndcg": [], "hr": []} for b in betas}
    rand_stats = {b: [] for b in betas}
    base_stats = {"ndcg": [], "hr": []}
    pos_hits = 0
    rng = np.random.default_rng(0)

    for pos in eligible:
        u = int(ev["users"][pos])
        test_item = int(ev["test_items"][pos])
        # 候选集布局为 [99 个随机未交互][训练期负反馈][测试项]，只取前 99 + 测试项
        cand = np.concatenate([
            ev["items"][ev["indptr"][pos] : ev["indptr"][pos] + 99],
            [test_item],
        ]).astype(np.int32)
        s = np.asarray(base.score(u, cand), dtype=np.float64)
        order = np.argsort(-s, kind="stable")
        top = cand[order[:10]]
        base_stats["ndcg"].append(ndcg_at_k(top, {test_item}, 10))
        base_stats["hr"].append(float(test_item in top))
        m = np.array([match(u, int(x), test_item) for x in cand], dtype=np.float64)
        pos_hits += int((m > 0).sum() > 0)
        s_norm = _minmax(s)
        m_rand = rng.permutation(m)  # 对照：同样的扰动幅度，但信号被打乱
        for b in betas:
            sc = s_norm + b * m
            o = np.argsort(-sc, kind="stable")
            t = cand[o[:10]]
            stats[b]["ndcg"].append(ndcg_at_k(t, {test_item}, 10))
            stats[b]["hr"].append(float(test_item in t))

            sc_r = s_norm + b * m_rand
            o_r = np.argsort(-sc_r, kind="stable")
            rand_stats[b].append(ndcg_at_k(cand[o_r[:10]], {test_item}, 10))

    n = len(eligible)
    if n == 0:
        raise SystemExit("没有可用用户：检查 --backend/--cache-only 与缓存键是否一致")
    base_arr = np.array(base_stats["ndcg"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(f"# 评论偏好实验（{args.backend} 后端）\n\n")
        fh.write(f"用户 {n}（有自己的评论 ≥{args.min_reviews} 条），候选集不含任何历史商品。\n\n")
        fh.write("| 方法 | NDCG@10 | HR@10 | Δ vs itemcf | 配对 t | 随机对照 NDCG |\n")
        fh.write("| --- | --- | --- | --- | --- | --- |\n")
        fh.write(f"| itemcf | {base_arr.mean():.4f} | {np.mean(base_stats['hr']):.4f} | — | — | — |\n")
        for b in betas:
            arr = np.array(stats[b]["ndcg"])
            d = arr - base_arr
            se = d.std(ddof=1) / np.sqrt(n) if n else 1.0
            fh.write(f"| itemcf + {b}·评论匹配 | {arr.mean():.4f} | {np.mean(stats[b]['hr']):.4f} | "
                     f"{d.mean():+.4f} | {d.mean()/se:+.2f} | {np.mean(rand_stats[b]):.4f} |\n")
        fh.write(f"\n候选中有评论信号的用户比例：{pos_hits/n:.1%}\n")
    print(f"written: {out}（{time.time()-t0:.0f}s）")
    print(f"itemcf NDCG {base_arr.mean():.4f}")
    for b in betas:
        arr = np.array(stats[b]["ndcg"]); d = arr - base_arr
        se = d.std(ddof=1) / np.sqrt(n)
        print(f"β={b}: NDCG {arr.mean():.4f} (Δ{d.mean():+.4f}, t={d.mean()/se:+.2f}) "
              f"随机对照 {np.mean(rand_stats[b]):.4f}")


if __name__ == "__main__":
    main()
