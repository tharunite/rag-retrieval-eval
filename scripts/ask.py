"""Ask one question.

    python3 scripts/ask.py "what does BM stand for in okapi bm25"
    python3 scripts/ask.py --mode dense --rerank --k 5 "..."
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.pipeline import RAG  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--index", default=os.path.join(ROOT, "index"))
    parser.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--generator", default="extractive", choices=["extractive", "ollama"])
    parser.add_argument("--model", default="qwen2.5:0.5b-instruct")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rag = RAG.load(args.index, with_dense=True, with_rerank=args.rerank)
    kwargs = {}
    if args.generator == "ollama":
        kwargs["model"] = args.model
    result = rag.ask(
        args.question,
        mode=args.mode,
        k=args.k,
        candidate_k=args.candidate_k,
        rerank=args.rerank,
        generator=args.generator,
        **kwargs
    )

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print("Q:", result["question"])
    print("A:", result["answer"])
    if result["citations"]:
        print("Sources:")
        for citation in result["citations"]:
            print("  [%s] %s" % (citation["chunk_id"], citation["title"]))
            print("     %s" % citation["url"])
    print("Retrieved (%s%s, k=%d):" % (
        result["retrieval"]["mode"],
        "+rerank" if result["retrieval"]["rerank"] else "",
        result["retrieval"]["k"],
    ))
    for passage in result["retrieval"]["passages"]:
        print("  - %-45s %s" % (passage["chunk_id"], passage["title"]))


if __name__ == "__main__":
    main()
