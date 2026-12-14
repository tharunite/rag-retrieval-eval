"""Dense retrieval with a small open bi-encoder.

Model: BAAI/bge-small-en-v1.5 (33M parameters, 384 dimensions), run locally
through onnxruntime via fastembed. No API key, no GPU. Documents are embedded
once at index time; queries are embedded at search time with the query
instruction the model was trained with.

Search is exact cosine similarity over a numpy matrix. At ~1.8k chunks a brute
force dot product takes milliseconds, so an ANN index would add complexity
without buying anything. That is the honest reason it is not here.
"""

import numpy as np

from .text import normalise_whitespace

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class DenseIndex:
    def __init__(self, model_name=DEFAULT_MODEL, cache_dir=None):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise SystemExit(
                "fastembed is not installed. Run: pip install -r requirements.txt"
            ) from exc
        self.model_name = model_name
        self.model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self.vectors = None

    def build(self, texts, batch_size=32):
        """Embed documents and store unit-normalised float32 vectors."""
        vectors = np.array(
            list(self.model.embed(texts, batch_size=batch_size)), dtype=np.float32
        )
        self.vectors = _normalise_rows(vectors)
        return self.vectors

    def embed_query(self, query):
        query = normalise_whitespace(query)
        try:
            vector = next(iter(self.model.query_embed([query])))
        except Exception:
            # models without a query instruction fall back to plain embedding
            vector = next(iter(self.model.embed([query])))
        vector = np.asarray(vector, dtype=np.float32)
        return vector / (np.linalg.norm(vector) + 1e-12)

    def search_indices(self, query, k=10):
        if self.vectors is None:
            raise ValueError("index is empty; call build() or load() first")
        scores = self.vectors @ self.embed_query(query)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order]

    def save(self, path):
        np.save(path, self.vectors)

    def load(self, path):
        self.vectors = np.load(path)
        return self.vectors


def _normalise_rows(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)
