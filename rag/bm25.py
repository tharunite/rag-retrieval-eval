"""Okapi BM25 over the chunk set, in pure Python.

Why this and not a library: the whole ranker is ~60 lines, it runs on any
machine, and it makes the lexical baseline something I can explain line by line
in an interview. k1 and b are the usual defaults (1.2, 0.75): k1 controls how
fast repeated terms stop adding score, b controls how hard long chunks are
penalised.
"""

import math
from collections import defaultdict

from .text import tokenize


class BM25:
    def __init__(self, chunk_ids, texts, k1=1.2, b=0.75):
        self.chunk_ids = list(chunk_ids)
        self.k1 = k1
        self.b = b
        self.doc_len = []
        self.postings = defaultdict(list)  # term -> [(doc_index, term_freq)]
        for index, text in enumerate(texts):
            tokens = tokenize(text)
            self.doc_len.append(len(tokens))
            counts = defaultdict(int)
            for token in tokens:
                counts[token] += 1
            for term, freq in counts.items():
                self.postings[term].append((index, freq))
        self.n_docs = len(self.chunk_ids)
        self.avg_len = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.idf = {}
        for term, plist in self.postings.items():
            df = len(plist)
            # BM25+ style idf, always positive, so rare terms cannot go negative
            self.idf[term] = math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query):
        """Return a list of (chunk_index, score) for every chunk that shares a term."""
        acc = defaultdict(float)
        for term in tokenize(query):
            if term not in self.postings:
                continue
            idf = self.idf[term]
            for index, freq in self.postings[term]:
                denom = freq + self.k1 * (
                    1 - self.b + self.b * self.doc_len[index] / self.avg_len
                )
                acc[index] += idf * freq * (self.k1 + 1) / denom
        return sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))

    def search(self, query, k=10):
        """Return the top k (chunk_id, score) pairs."""
        return [(self.chunk_ids[i], s) for i, s in self.scores(query)[:k]]

    def search_indices(self, query, k=10):
        return self.scores(query)[:k]
