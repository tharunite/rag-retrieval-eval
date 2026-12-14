"""The end-to-end object used by the scripts and the evaluation.

    question -> retrieve (BM25 and/or dense) -> optional cross-encoder rerank
             -> top k passages -> generator -> answer with citations
"""

import json
import os

from .bm25 import BM25
from .chunking import Chunk
from .dense import DEFAULT_MODEL as DENSE_MODEL, DenseIndex
from .generate import answer as build_answer
from .hybrid import reciprocal_rank_fusion
from .rerank import CrossEncoderReranker


class RAG:
    def __init__(self, chunks, bm25, dense=None, reranker=None):
        self.chunks = chunks
        self.by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, index_dir="index", with_dense=True, with_rerank=False, cache_dir=None):
        chunks = load_chunks(index_dir)
        bm25 = BM25([c.chunk_id for c in chunks], [c.text for c in chunks])
        dense = None
        if with_dense:
            dense = DenseIndex(cache_dir=cache_dir)
            dense.load(os.path.join(index_dir, "dense_vectors.npy"))
        reranker = CrossEncoderReranker(cache_dir=cache_dir) if with_rerank else None
        return cls(chunks, bm25, dense, reranker)

    # -------------------------------------------------------------- retrieval
    def retrieve(self, question, mode="hybrid", k=5, candidate_k=50, rerank=False):
        """Return [(chunk_id, score)] best first."""
        if mode == "bm25":
            ranked = [cid for cid, _ in self.bm25.search(question, k=candidate_k)]
        elif mode == "dense":
            if self.dense is None:
                raise SystemExit("dense index not loaded")
            ranked = [
                self.chunks[i].chunk_id
                for i, _ in self.dense.search_indices(question, k=candidate_k)
            ]
        elif mode == "hybrid":
            if self.dense is None:
                raise SystemExit("dense index not loaded")
            lexical = [cid for cid, _ in self.bm25.search(question, k=candidate_k)]
            semantic = [
                self.chunks[i].chunk_id
                for i, _ in self.dense.search_indices(question, k=candidate_k)
            ]
            ranked = [cid for cid, _ in reciprocal_rank_fusion([lexical, semantic])]
        else:
            raise SystemExit("unknown retrieval mode: %s" % mode)

        if rerank:
            if self.reranker is None:
                self.reranker = CrossEncoderReranker()
            candidates = [(cid, self.by_id[cid].text) for cid in ranked[:candidate_k]]
            reranked = self.reranker.rerank(question, candidates, top_k=k)
            return reranked
        return [(cid, None) for cid in ranked[:k]]

    # --------------------------------------------------------------- answering
    def passages(self, ranked):
        out = []
        for chunk_id, _ in ranked:
            chunk = self.by_id[chunk_id]
            out.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "url": chunk.url,
                    "text": chunk.text,
                }
            )
        return out

    def ask(self, question, mode="hybrid", k=5, candidate_k=50, rerank=False,
            generator="extractive"):
        ranked = self.retrieve(
            question, mode=mode, k=k, candidate_k=candidate_k, rerank=rerank
        )
        passages = self.passages(ranked)
        result = build_answer(question, passages, generator=generator)
        result["question"] = question
        result["retrieval"] = {
            "mode": mode,
            "rerank": rerank,
            "k": k,
            "passages": passages,
        }
        return result


def load_chunks(index_dir="index"):
    path = os.path.join(index_dir, "chunks.jsonl")
    if not os.path.exists(path):
        raise SystemExit(
            "%s is missing. Run: python3 scripts/build_index.py" % path
        )
    chunks = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            chunks.append(Chunk(**row))
    return chunks


def save_chunks(chunks, index_dir="index"):
    os.makedirs(index_dir, exist_ok=True)
    with open(os.path.join(index_dir, "chunks.jsonl"), "w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk.__dict__, ensure_ascii=False) + "\n")
