"""Run the retrieval evaluation and write eval/results.md + eval/results.json.

    python3 scripts/run_eval.py
"""

import argparse
import datetime
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.evaluate import evaluate, load_questions, render_markdown  # noqa: E402
from rag.pipeline import RAG, load_chunks  # noqa: E402

KS = (1, 3, 5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=os.path.join(ROOT, "eval", "questions.jsonl"))
    parser.add_argument("--index", default=os.path.join(ROOT, "index"))
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--skip-rerank", action="store_true")
    parser.add_argument("--out", default=os.path.join(ROOT, "eval", "results.md"))
    parser.add_argument("--json-out", default=os.path.join(ROOT, "eval", "results.json"))
    args = parser.parse_args()

    questions = load_questions(args.questions)
    chunks = load_chunks(args.index)
    rag = RAG.load(args.index, with_dense=True, with_rerank=not args.skip_rerank)

    systems = [
        ("bm25", lambda q: [cid for cid, _ in rag.retrieve(q, mode="bm25", k=args.candidate_k)]),
        ("dense", lambda q: [cid for cid, _ in rag.retrieve(q, mode="dense", k=args.candidate_k)]),
        ("hybrid", lambda q: [cid for cid, _ in rag.retrieve(q, mode="hybrid", k=args.candidate_k)]),
    ]
    if not args.skip_rerank:
        systems.append(
            (
                "hybrid+rerank",
                lambda q: [
                    cid
                    for cid, _ in rag.retrieve(
                        q, mode="hybrid", k=args.candidate_k,
                        candidate_k=args.candidate_k, rerank=True,
                    )
                ],
            )
        )

    results = []
    for name, fn in systems:
        start = time.time()
        results.append(evaluate(name, fn, questions, chunks, ks=KS, depth=args.candidate_k))
        results[-1]["seconds"] = round(time.time() - start, 1)

    meta = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "n_questions": len(questions),
        "n_chunks": len(chunks),
        "n_docs": len({c.doc_id for c in chunks}),
        "ks": list(KS),
        "candidate_k": args.candidate_k,
        "note": "Relevance is passage level: a retrieved chunk counts if it contains the labelled gold quote.",
    }
    markdown = render_markdown(results, meta)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(markdown)
    with open(args.json_out, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "results": results}, fh, indent=2)

    print(markdown)
    print("wrote", args.out, "and", args.json_out)


if __name__ == "__main__":
    main()
