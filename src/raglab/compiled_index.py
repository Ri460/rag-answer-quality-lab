"""BM25 that loads from a prebuilt file instead of tokenising at boot.

The scoring is the same as `raglab.index.BM25Index`: same k1, same b, same
tokeniser, same idf. Only the data layout changes. The eval runs build the
index in memory from the chunk texts; the web demo loads flat arrays that
`scripts/build_web_index.py` wrote once, because a 512 MB instance should not
spend its cold start tokenising 1.2 million words.
"""
from pathlib import Path

import numpy as np

from .textutil import tokenize


class CompiledBM25:
    """Okapi BM25 over a prebuilt inverted index held in numpy arrays."""

    def __init__(self, npz_path, terms_path):
        data = np.load(npz_path)
        self.post_doc = data["post_doc"]
        self.post_tf = data["post_tf"]
        self.offsets = data["offsets"]
        self.idf = data["idf"]
        self.doc_len = data["doc_len"]
        self.avg_len = float(data["avg_len"])
        self.k1 = float(data["k1"])
        self.b = float(data["b"])

        raw_terms = Path(terms_path).read_text(encoding="utf-8").split("\n")
        self.terms = [term for term in raw_terms if term]
        self.term_ids = {term: i for i, term in enumerate(self.terms)}
        self.n_docs = int(self.doc_len.shape[0])

        # Length normalisation depends only on the document, so it is computed once.
        self.norm = self.k1 * (1 - self.b + self.b * self.doc_len / (self.avg_len or 1))

    def scores(self, query):
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for term in tokenize(query):
            term_id = self.term_ids.get(term)
            if term_id is None:
                continue
            start, end = int(self.offsets[term_id]), int(self.offsets[term_id + 1])
            docs = self.post_doc[start:end]
            tf = self.post_tf[start:end]
            scores[docs] += self.idf[term_id] * (tf * (self.k1 + 1)) / (tf + self.norm[docs])
        return scores

    def search(self, query, k=5):
        scores = self.scores(query)
        # Stable sort, so equal scores keep document order, same as the eval code.
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]
