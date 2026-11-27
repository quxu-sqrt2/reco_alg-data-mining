"""图书评论的七类属性：剧情、人物、节奏、文笔、世界观、结局、情感。"""

from __future__ import annotations

import re
from collections import defaultdict

ASPECTS = {
    "剧情": ["plot", "story", "storyline", "narrative", "premise", "twist", "predictable",
             "suspense", "mystery", "adventure"],
    "人物": ["character", "characters", "protagonist", "heroine", "hero", "villain",
             "personality", "relatable", "likeable", "cast", "development"],
    "节奏": ["pacing", "pace", "slow", "fast", "boring", "drags", "dragged", "dull",
             "tedious", "length", "long", "short", "rushed"],
    "文笔": ["writing", "prose", "style", "language", "sentences", "descriptive",
             "lyrical", "beautifully written", "poetic", "dialogue"],
    "世界观": ["world", "worldbuilding", "world-building", "setting", "universe", "fantasy",
               "magic", "atmosphere", "lore", "mythology"],
    "结局": ["ending", "ends", "finale", "conclusion", "climax", "epilogue"],
    "情感": ["emotional", "touching", "moving", "heartwarming", "cry", "tears", "funny",
             "hilarious", "laugh", "charming", "sweet", " heartbreaking"],
}
CUE_TO_ASPECT = {w: a for a, ws in ASPECTS.items() for w in ws}
POSITIVE = {"good", "great", "excellent", "amazing", "wonderful", "love", "loved", "best",
            "perfect", "brilliant", "enjoyable", "fun", "strong", "superb", "fantastic",
            "recommend", "well", "nice", "impressive", "solid", "beautiful", "favorite"}
NEGATIVE = {"bad", "worse", "worst", "terrible", "awful", "boring", "dull", "poor", "weak",
            "annoying", "disappointing", "disappointed", "waste", "hate", "hated", "stupid",
            "lame", "predictable", "confusing", "messy", "flat", "generic", "rushed"}
TOKEN = re.compile(r"[a-z][a-z'-]*")


def extract(text: str, rating: float) -> dict[str, float]:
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


def tally_from_cache(reviews, cache, max_reviews: int | None = None):
    """与 tally 相同，但属性来自 LLM 缓存（键为评论内容哈希）。"""
    from .llm import key_of

    user_mentions = defaultdict(lambda: defaultdict(int))
    book_pos = defaultdict(lambda: defaultdict(int))
    book_neg = defaultdict(lambda: defaultdict(int))
    user_item_counts = defaultdict(lambda: defaultdict(int))
    user_review_count = defaultdict(int)
    for k, rec in enumerate(reviews):
        if max_reviews and k >= max_reviews:
            break
        u, b = rec["u"], rec["b"]
        aspects = cache.get(key_of(rec["text"])) or {}
        user_review_count[u] += 1
        for aspect, polarity in aspects.items():
            if polarity not in (1, -1):
                continue
            user_mentions[u][aspect] += 1
            user_item_counts[(u, b)][aspect] += 1
            if polarity > 0:
                book_pos[b][aspect] += 1
            else:
                book_neg[b][aspect] += 1
    return user_mentions, book_pos, book_neg, user_item_counts, user_review_count


def tally(reviews, max_reviews: int | None = None, key_filter=None):
    """统计用户关注度与图书口碑。

    返回 (user_mentions, book_pos, book_neg, user_item_counts)，
    最后一个用于剔除用户自己对测试项的评论。
    """
    user_mentions = defaultdict(lambda: defaultdict(int))
    book_pos = defaultdict(lambda: defaultdict(int))
    book_neg = defaultdict(lambda: defaultdict(int))
    user_item_counts = defaultdict(lambda: defaultdict(int))
    user_review_count = defaultdict(int)
    for k, rec in enumerate(reviews):
        if max_reviews and k >= max_reviews:
            break
        if key_filter is not None:
            from .llm import key_of
            if key_of(rec["text"]) not in key_filter:
                continue
        u, b, rating = rec["u"], rec["b"], rec["rating"]
        aspects = extract(rec["text"], rating)
        user_review_count[u] += 1
        for aspect, polarity in aspects.items():
            user_mentions[u][aspect] += 1
            user_item_counts[(u, b)][aspect] += 1
            if polarity > 0:
                book_pos[b][aspect] += 1
            elif polarity < 0:
                book_neg[b][aspect] += 1
    return user_mentions, book_pos, book_neg, user_item_counts, user_review_count
