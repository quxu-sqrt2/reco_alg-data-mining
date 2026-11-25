"""正负反馈画像、内容偏好、融合模型。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import n_items, n_users


def build_signals(data, min_rating: float = 4.0, max_rating: float = 2.0):
    """返回 (liked, disliked) 两个 user×item 二值矩阵，取自训练集。"""
    tr = data["train"]
    shape = (n_users(data), n_items(data))

    def make(mask):
        return csr_matrix(
            (np.ones(int(mask.sum()), dtype=np.float32), (tr["user"][mask], tr["item"][mask])),
            shape=shape,
        ).tocsr()

    return make(tr["rating"] >= min_rating), make(tr["rating"] <= max_rating)


class SVDRating:
    """全部评分做商品均值中心化后的矩阵分解。

    这是"直接用上低分"的对照：不区分喜欢与厌恶，让模型自己从 1–5 星里学。
    """

    name = "svd-mf"

    def __init__(self, data, rank: int = 32, seed: int = 0):
        tr = data["train"]
        n_item, n_user = n_items(data), n_users(data)
        sums = np.bincount(tr["item"], weights=tr["rating"].astype(np.float64), minlength=n_item)
        counts = np.bincount(tr["item"], minlength=n_item)
        self.item_mean = np.divide(sums, counts, out=np.zeros(n_item), where=counts > 0)
        residual = tr["rating"] - self.item_mean[tr["item"]]
        matrix = csr_matrix((residual, (tr["user"], tr["item"])), shape=(n_user, n_item))
        svd = TruncatedSVD(n_components=rank, random_state=seed)
        self.user_factors = svd.fit_transform(matrix)
        self.item_factors = svd.components_

    def score(self, user: int, candidates: np.ndarray) -> np.ndarray:
        return (
            self.item_mean[candidates]
            + self.user_factors[user] @ self.item_factors[:, candidates]
        )


def _sum_rows(matrix: csr_matrix, indices: np.ndarray) -> csr_matrix:
    """把若干行相加，保持稀疏，避免每次都分配长度=用户数/词表大小的稠密向量。"""
    if len(indices) == 0:
        return csr_matrix((1, matrix.shape[1]), dtype=matrix.dtype)
    block = matrix[indices]
    total = block[0]
    for row in range(1, block.shape[0]):
        total = total + block[row]
    return total


def _l2_normalize(vector: csr_matrix) -> csr_matrix:
    norm = np.sqrt(vector.multiply(vector).sum())
    return vector / norm if norm > 0 else vector


class PNProfile:
    """正画像 − α·负画像，item-item 余弦相似度。

    score(u, x) = Σ_{i∈喜欢(u)} cos(i,x) − α · Σ_{j∈讨厌(u)} cos(j,x)
    """

    name = "pn-profile"

    def __init__(self, data, alpha: float = 1.0):
        liked, disliked = build_signals(data)
        self.liked, self.disliked = liked, disliked
        self.alpha = alpha
        self.by_item_liked = self._normalized_columns(liked)
        self.by_item_disliked = self._normalized_columns(disliked)

    @staticmethod
    def _normalized_columns(matrix: csr_matrix) -> csr_matrix:
        norms = np.sqrt(np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64))
        norms[norms == 0] = 1.0
        return (matrix @ diags(1.0 / norms)).T.tocsr()

    def _raw(self, user: int) -> tuple[np.ndarray, np.ndarray]:
        pos = _sum_rows(self.by_item_liked, self.liked.indices[self.liked.indptr[user] : self.liked.indptr[user + 1]])
        neg = _sum_rows(self.by_item_disliked, self.disliked.indices[self.disliked.indptr[user] : self.disliked.indptr[user + 1]])
        return pos, neg

    def score(self, user: int, candidates: np.ndarray) -> np.ndarray:
        pos, neg = self._raw(user)
        liked_part = np.asarray((self.by_item_liked[candidates] @ pos.T).todense()).ravel()
        disliked_part = np.asarray((self.by_item_disliked[candidates] @ neg.T).todense()).ravel()
        return liked_part - self.alpha * disliked_part


class ContentModel:
    """商品文本的 TF-IDF 画像：喜欢商品的文本均值 − α·讨厌商品的文本均值。"""

    name = "content"

    def __init__(self, data, text_path: str | Path, items_file: str | Path,
                 alpha: float = 1.0, min_df: int = 3, max_features: int = 200_000):
        liked, disliked = build_signals(data)
        self.liked, self.disliked = liked, disliked
        self.alpha = alpha

        asins = Path(items_file).read_text(encoding="utf-8").split()
        texts = {}
        with open(text_path, encoding="utf-8") as fh:
            for line in fh:
                asin, _, body = line.partition("\t")
                texts[asin] = body.rstrip("\n")
        corpus = [texts.get(asin, "") for asin in asins]
        vectorizer = TfidfVectorizer(
            stop_words="english", min_df=min_df, max_features=max_features, sublinear_tf=True
        )
        self.matrix = vectorizer.fit_transform(corpus).tocsr()
        self.n_items = len(asins)

    def _profile(self, user: int, signal: csr_matrix) -> csr_matrix:
        rows = signal.indices[signal.indptr[user] : signal.indptr[user + 1]]
        return _l2_normalize(_sum_rows(self.matrix, rows))

    def score(self, user: int, candidates: np.ndarray) -> np.ndarray:
        block = self.matrix[candidates]
        liked_part = np.asarray((block @ self._profile(user, self.liked).T).todense()).ravel()
        disliked_part = np.asarray((block @ self._profile(user, self.disliked).T).todense()).ravel()
        return liked_part - self.alpha * disliked_part


class WithTieBreak:
    """并列时按商品热门度排序。

    ItemCF 这类模型对大量未交互商品给出相同的 0 分，稳定排序会按候选列表
    原始顺序（随机）打破并列。这里先把分数 min-max 归一化到 [0,1]（不改变
    排序），再加一个 1e-3 量级的热门先验：只在分数相同时起作用，不会淹没
    本身量级很小的信号（如 TF-IDF 余弦）。
    """

    def __init__(self, model, counts: np.ndarray, eps: float = 1e-3, name: str | None = None):
        self.model = model
        top = float(counts.max()) or 1.0
        self.prior = counts.astype(np.float64) / top
        self.eps = eps
        self.name = name or f"{getattr(model, 'name', 'model')}+热门并列"

    def score(self, user: int, candidates: np.ndarray) -> np.ndarray:
        raw = np.asarray(self.model.score(user, candidates), dtype=np.float64)
        return _minmax(raw) + self.eps * self.prior[candidates]


def _minmax(values: np.ndarray) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-12:
        return np.zeros_like(values)
    return (values - low) / (high - low)


class Fusion:
    """各分量在候选集内做 min-max 归一化后加权求和。"""

    name = "fusion"

    def __init__(self, parts, name: str = "fusion"):
        self.parts = parts
        self.name = name

    def score(self, user: int, candidates: np.ndarray) -> np.ndarray:
        total = np.zeros(len(candidates))
        for model, weight in self.parts:
            if weight:
                total += weight * _minmax(np.asarray(model.score(user, candidates), dtype=np.float64))
        return total
