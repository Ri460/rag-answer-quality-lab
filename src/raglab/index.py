"""Three retrievers over the same chunks: BM25, dense vectors, and a hybrid.

BM25 is written out by hand so the project has no search library to install.
The dense retriever is optional and imports sentence-transformers only when
you ask for it.
"""
import math
from pathlib import Path

from . import config
from .textutil import tokenize


class BM25Index:
    """Okapi BM25 over a hand-built inverted index."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(t) for t in texts]
        self.doc_len = [len(toks) for toks in self.doc_tokens]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0

        self.postings = {}
        for doc_idx, tokens in enumerate(self.doc_tokens):
            counts = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for token, tf in counts.items():
                self.postings.setdefault(token, []).append((doc_idx, tf))

        total = len(self.doc_tokens)
        self.idf = {
            term: math.log(1 + (total - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }

    def scores(self, query):
        query_terms = tokenize(query)
        scores = [0.0] * len(self.doc_tokens)
        for term in query_terms:
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_idx, tf in plist:
                length_norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_idx] / (self.avg_len or 1))
                scores[doc_idx] += idf * (tf * (self.k1 + 1)) / (tf + length_norm)
        return scores

    def search(self, query, k=5):
        scores = self.scores(query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(i, scores[i]) for i in ranked if scores[i] > 0]


class DenseIndex:
    """Cosine similarity over MiniLM embeddings, cached in cache/."""

    def __init__(self, texts, model_name=None, cache_key="dense"):
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self.np = np
        self.model_name = model_name or config.DENSE_MODEL
        cache_path = config.CACHE_DIR / f"{cache_key}_embeddings.npy"
        if cache_path.exists():
            matrix = np.load(cache_path)
            if matrix.shape[0] == len(texts):
                self.matrix = matrix
                return
        model = SentenceTransformer(self.model_name)
        matrix = model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, matrix)
        self.matrix = matrix
        self.model = model

    def _encode_query(self, query):
        import numpy as np
        from sentence_transformers import SentenceTransformer

        if not hasattr(self, "model"):
            self.model = SentenceTransformer(self.model_name)
        vec = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        return vec[0]

    def search(self, query, k=5):
        np = self.np
        query_vec = self._encode_query(query)
        scores = self.matrix @ query_vec
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order]


class HybridIndex:
    """Reciprocal rank fusion of two rankers. No score scaling needed."""

    def __init__(self, primary, secondary, rrf_k=60):
        self.primary = primary
        self.secondary = secondary
        self.rrf_k = rrf_k

    def search(self, query, k=5):
        fused = {}
        for ranker in (self.primary, self.secondary):
            for rank, (doc_idx, _) in enumerate(ranker.search(query, k=max(k * 4, 20))):
                fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [(doc_idx, score) for doc_idx, score in ranked]


def build_index(kind, chunks, chunk_label="default"):
    """kind: bm25, dense or hybrid."""
    texts = [c.text for c in chunks]
    if kind == "bm25":
        return BM25Index(texts)
    if kind == "dense":
        return DenseIndex(texts, cache_key=f"dense_{chunk_label}")
    if kind == "hybrid":
        return HybridIndex(
            BM25Index(texts), DenseIndex(texts, cache_key=f"dense_{chunk_label}")
        )
    raise ValueError(f"unknown retriever: {kind}")
