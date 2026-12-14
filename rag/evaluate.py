"""Retrieval evaluation.

Relevance is defined at passage level: a retrieved chunk counts as correct if it
contains the labelled gold quote for that question. Labels store the quote text
rather than a chunk id, so re-chunking with different parameters does not
invalidate the set, and every chunk that genuinely carries the answer counts
(the chunk overlap can put the same sentence in two neighbouring chunks).
"""

import json
import statistics

from .text import normalise_whitespace


def _norm(text):
    text = (
        text.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2019", "'")
        .replace("\u2212", "-")
    )
    return normalise_whitespace(text).lower()


def load_questions(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def gold_chunk_ids(chunks, question):
    quote = _norm(question["gold_quote"])
    return {c.chunk_id for c in chunks if quote in _norm(c.text)}


def evaluate(name, retrieve_fn, questions, chunks, ks=(1, 3, 5), depth=10):
    """retrieve_fn(question) -> ordered list of chunk ids."""
    gold_cache = {q["id"]: gold_chunk_ids(chunks, q) for q in questions}
    per_question = []
    for question in questions:
        gold = gold_cache[question["id"]]
        ranked = list(retrieve_fn(question["question"]))
        rank = None
        for position, chunk_id in enumerate(ranked, start=1):
            if chunk_id in gold:
                rank = position
                break
        per_question.append(
            {
                "id": question["id"],
                "type": question.get("type", "unknown"),
                "question": question["question"],
                "gold_doc": question["gold_doc"],
                "rank": rank,
                "ranked": ranked[:depth],
            }
        )

    def summarise(rows):
        out = {}
        for k in ks:
            out["recall@%d" % k] = round(
                sum(1 for r in rows if r["rank"] and r["rank"] <= k) / max(1, len(rows)), 3
            )
        out["mrr@%d" % depth] = round(
            statistics.mean(
                (1.0 / r["rank"]) if r["rank"] and r["rank"] <= depth else 0.0
                for r in rows
            ),
            3,
        )
        out["n"] = len(rows)
        return out

    result = {"system": name, "overall": summarise(per_question), "by_type": {}}
    for qtype in sorted({r["type"] for r in per_question}):
        result["by_type"][qtype] = summarise([r for r in per_question if r["type"] == qtype])
    result["per_question"] = per_question
    return result


def render_markdown(results, meta, k_report=5, max_failures=8):
    """Build eval/results.md from a list of evaluate() results."""
    lines = ["# Retrieval evaluation", ""]
    lines.append("Run on %s." % meta.get("timestamp", "n/a"))
    lines.append(
        "%d labelled questions over %d chunks from %d documents. %s"
        % (meta["n_questions"], meta["n_chunks"], meta["n_docs"], meta.get("note", ""))
    )
    lines += ["", "## Overall", ""]
    header = "| system | " + " | ".join("recall@%d" % k for k in meta["ks"]) + " | MRR@10 |"
    lines.append(header)
    lines.append("|" + "---|" * (len(meta["ks"]) + 2))
    for result in results:
        row = [result["system"]]
        row += ["%.3f" % result["overall"]["recall@%d" % k] for k in meta["ks"]]
        row.append("%.3f" % result["overall"]["mrr@10"])
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Split by question type", ""]
    lines.append("| system | type | n | recall@5 | MRR@10 |")
    lines.append("|---|---|---|---|---|")
    for result in results:
        for qtype, stats in result["by_type"].items():
            lines.append(
                "| %s | %s | %d | %.3f | %.3f |"
                % (result["system"], qtype, stats["n"], stats["recall@5"], stats["mrr@10"])
            )

    lines += ["", "## Questions the best system did not get into the top %d" % k_report, ""]
    best = results[-1]
    misses = [r for r in best["per_question"] if not r["rank"] or r["rank"] > k_report]
    if not misses:
        lines.append("None.")
    for row in misses[:max_failures]:
        lines.append(
            "- `%s` (%s) rank=%s gold=%s top1=%s :: %s"
            % (
                row["id"],
                row["type"],
                row["rank"],
                row["gold_doc"],
                row["ranked"][0].split("::")[0] if row["ranked"] else "-",
                row["question"],
            )
        )
    lines.append("")
    return "\n".join(lines)
