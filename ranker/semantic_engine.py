"""Semantic engine — TF-IDF only (no network, no model download). CPU-only, fast."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SemanticEngine:
    def __init__(self, model_name=None):
        self.mode = 'tfidf'
        print("   Using TF-IDF (sklearn) — no network, no GPU")

    def batch_similarity(self, query: str, docs: list) -> np.ndarray:
        if not docs:
            return np.array([])
        docs = [str(d) if d else "empty" for d in docs]
        query = str(query) if query else "empty"

        vec = TfidfVectorizer(
            max_features=20000,
            stop_words='english',
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            max_df=0.95
        )
        mat = vec.fit_transform([query] + docs)
        sims = cosine_similarity(mat[0:1], mat[1:]).flatten()
        return sims.astype(np.float32)