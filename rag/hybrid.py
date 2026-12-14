"""Combining retrievers.

Reciprocal rank fusion (RRF) is used instead of adding the raw scores: BM25
scores are unbounded and cosine scores sit in [-1, 1], so any weighted sum needs
a calibration step that changes as the corpus changes. RRF only looks at ranks,
which makes it parameter-free apart from the smoothing constant k (60 is the
value from the original paper).
"""


def reciprocal_rank_fusion(runs, k=60, weights=None):
    """Fuse ranked lists of chunk ids.

    runs: list of ordered chunk_id lists (best first)
    k:    RRF smoothing constant
    """
    if weights is None:
        weights = [1.0] * len(runs)
    fused = {}
    for run, weight in zip(runs, weights):
        for rank, chunk_id in enumerate(run, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
