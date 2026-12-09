"""Non-neural and frozen-encoder baselines: majority class, TF-IDF + LR, MiniLM embeddings + LR."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from downshift.labels import NUM_LABELS

ENCODER_ID = "sentence-transformers/all-MiniLM-L6-v2"
C_GRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


class Majority:
    def fit(self, texts: list[str], y: np.ndarray) -> "Majority":
        counts = np.bincount(y, minlength=NUM_LABELS)
        self.proba_ = counts / counts.sum()
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return np.tile(self.proba_, (len(texts), 1))


def tfidf_lr(c: float) -> Pipeline:
    feats = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
        ]
    )
    return Pipeline([("tfidf", feats), ("lr", LogisticRegression(C=c, max_iter=3000))])


class EmbedLR:
    """Frozen sentence embeddings (mean-pooled, L2-normalised) fed to logistic regression."""

    def __init__(self, encoder, c: float):
        self.encoder = encoder
        self.lr = LogisticRegression(C=c, max_iter=3000)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.encoder.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True)

    def fit(self, texts: list[str], y: np.ndarray, emb: np.ndarray | None = None) -> "EmbedLR":
        self.lr.fit(self.embed(texts) if emb is None else emb, y)
        return self

    def predict_proba(self, texts: list[str], emb: np.ndarray | None = None) -> np.ndarray:
        return self.lr.predict_proba(self.embed(texts) if emb is None else emb)


def load_encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(ENCODER_ID, device="cpu")
