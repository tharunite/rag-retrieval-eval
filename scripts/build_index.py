"""Build the chunk set and the dense vector index.

    python3 scripts/build_index.py

Writes index/chunks.jsonl, index/dense_vectors.npy and index/build_report.json.
The BM25 index is not persisted: it rebuilds from chunks.jsonl in under a second.
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.bm25 import BM25  # noqa: E402
from rag.chunking import chunk_corpus  # noqa: E402
from rag.corpus import load_corpus  # noqa: E402
from rag.dense import DenseIndex  # noqa: E402
from rag.pipeline import save_chunks  # noqa: E402
from rag.text import tokenize  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=os.path.join(ROOT, "corpus"))
    parser.add_argument("--index", default=os.path.join(ROOT, "index"))
    parser.add_argument("--cache-dir", default=os.path.join(ROOT, ".model_cache"))
    parser.add_argument("--target-tokens", type=int, default=180)
    parser.add_argument("--overlap-tokens", type=int, default=40)
    parser.add_argument("--skip-dense", action="store_true")
    args = parser.parse_args()

    start = time.time()
    docs = load_corpus(args.corpus)
    chunks = chunk_corpus(
        docs,
        target_tokens=args.target_tokens,
        overlap_tokens=args.overlap_tokens,
    )
    save_chunks(chunks, args.index)

    vocab = set()
    for chunk in chunks:
        vocab.update(tokenize(chunk.text))
    bm25 = BM25([c.chunk_id for c in chunks], [c.text for c in chunks])

    report = {
        "documents": len(docs),
        "chunks": len(chunks),
        "avg_chunk_tokens": round(sum(c.n_tokens for c in chunks) / len(chunks), 1),
        "max_chunk_tokens": max(c.n_tokens for c in chunks),
        "vocabulary": len(vocab),
        "bm25_avg_doc_len": round(bm25.avg_len, 1),
        "target_tokens": args.target_tokens,
        "overlap_tokens": args.overlap_tokens,
        "corpus_chars": sum(len(d.text) for d in docs),
    }

    if not args.skip_dense:
        dense_start = time.time()
        dense = DenseIndex(cache_dir=args.cache_dir)
        dense.build([c.text for c in chunks])
        dense.save(os.path.join(args.index, "dense_vectors.npy"))
        report["dense_model"] = dense.model_name
        report["dense_dim"] = int(dense.vectors.shape[1])
        report["dense_build_seconds"] = round(time.time() - dense_start, 1)

    vectors_path = os.path.join(args.index, "dense_vectors.npy")
    if args.skip_dense and os.path.exists(vectors_path):
        import numpy as np

        vectors = np.load(vectors_path, mmap_mode="r")
        report["dense_model"] = "BAAI/bge-small-en-v1.5"
        report["dense_dim"] = int(vectors.shape[1])
        report["dense_rows"] = int(vectors.shape[0])
    report["total_seconds"] = round(time.time() - start, 1)
    os.makedirs(args.index, exist_ok=True)
    with open(os.path.join(args.index, "build_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
