"""Cross-encoder reranking of a candidate list.

The bi-encoder scores query and passage separately, which is fast but loses the
interaction between the two. A cross-encoder reads them together and is much
more accurate, and much slower, so it only sees the top candidates from the
first stage.

Model: Xenova/ms-marco-MiniLM-L-6-v2, run locally through onnxruntime.
"""

DEFAULT_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model_name=DEFAULT_MODEL, cache_dir=None):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise SystemExit(
                "fastembed with cross-encoder support is required for --rerank. "
                "Run: pip install -r requirements.txt"
            ) from exc
        self.model_name = model_name
        self.model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)

    def rerank(self, query, candidates, top_k=None):
        """candidates: list of (chunk_id, text). Returns the same shape, reordered."""
        if not candidates:
            return []
        texts = [text for _, text in candidates]
        scores = list(self.model.rerank(query, texts))
        ordered = sorted(
            zip(candidates, scores), key=lambda pair: -float(pair[1])
        )
        result = [(chunk_id, float(score)) for (chunk_id, _), score in ordered]
        return result[:top_k] if top_k else result
