"""Turning retrieved passages into an answer.

Two generators:

extractive (default)
    No language model. The question terms are scored against every sentence in
    the retrieved passages, and the best one or two sentences are returned
    verbatim with their source. It cannot invent a fact, and it is the reason
    every answer here is checkable. The cost is fluency: the answer is a quote,
    not a sentence written for the question.

ollama (optional, local)
    Sends the same passages to a model served by Ollama on localhost and asks
    for a grounded answer with bracketed citations. Requires Ollama running
    locally; nothing is sent to a paid API. See README for why this is not the
    default on this machine.
"""

import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter

from .text import tokenize

SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"(\[])')
MIN_ANSWER_SCORE = 0.34  # below this the extractive generator abstains
ANAPHORA = ("it ", "its ", "this ", "these ", "they ", "their ", "such ", "he ", "she ")

PROMPT = """You answer questions using only the numbered passages below.
Rules:
- Use only facts stated in the passages.
- Cite the passage number in square brackets after each sentence you write.
- If the passages do not contain the answer, say "The corpus does not answer this" and stop.
- Do not add background knowledge.

Passages:
{passages}

Question: {question}

Answer:"""


JUNK = re.compile(r"==|\|\s*$|^\W*$")


def split_sentences(text):
    """Sentence split, dropping wiki headings and table debris."""
    out = []
    for sentence in SENTENCE_SPLIT.split(text):
        sentence = sentence.strip()
        if len(sentence) < 25 or JUNK.search(sentence):
            continue
        out.append(sentence)
    return out


def _idf(question_terms, sentences):
    df = Counter()
    for sentence in sentences:
        df.update(set(tokenize(sentence)))
    n = max(1, len(sentences))
    return {t: math.log(1 + n / (1 + df.get(t, 0))) for t in question_terms}


def _answer_type_bonus(question, sentence):
    """Small bonus when the sentence has the shape of the expected answer.

    "When ..." wants a year, "who ..." wants a name, "how many ..." wants a
    number. Without this the extractive reader prefers sentences that merely
    repeat the topic words, which is how a "who introduced X" question ends up
    quoting a paragraph about X and never the name.
    """
    q = question.lower()
    bonus = 0.0
    if re.search(r"\b(when|what year|which year|how long ago)\b", q):
        if re.search(r"\b(1[89]\d\d|20\d\d)\b", sentence):
            bonus += 0.30
    if re.search(r"\b(who|whose|which (person|researcher|author))\b", q):
        if re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", sentence):
            bonus += 0.30
    if re.search(r"\bhow many\b", q):
        if re.search(r"\b\d+\b", sentence):
            bonus += 0.20
    return bonus


def score_sentences(question, passages):
    """Score every sentence of every passage against the question.

    passages: list of dicts with "chunk_id", "text"
    Returns a list of dicts sorted by score, each carrying its source passage.
    """
    question_terms = list(dict.fromkeys(tokenize(question)))
    if not question_terms:
        return []
    all_sentences = [s for p in passages for s in split_sentences(p["text"])]
    idf = _idf(question_terms, all_sentences)
    total_weight = sum(idf[t] for t in question_terms) or 1.0

    scored = []
    for passage in passages:
        for position, sentence in enumerate(split_sentences(passage["text"])):
            tokens = tokenize(sentence)
            if not tokens:
                continue
            present = set(tokens)
            coverage = sum(idf[t] for t in question_terms if t in present) / total_weight
            hits = sum(1 for t in tokens if t in set(question_terms))
            density = hits / math.sqrt(len(tokens))
            score = coverage + 0.15 * density + _answer_type_bonus(question, sentence)
            scored.append(
                {
                    "score": round(score, 4),
                    "sentence": sentence,
                    "chunk_id": passage["chunk_id"],
                    "doc_id": passage.get("doc_id"),
                    "title": passage.get("title"),
                    "url": passage.get("url"),
                    "position": position,
                }
            )
    scored.sort(key=lambda item: (-item["score"], item["chunk_id"], item["position"]))
    return scored


def extractive_answer(question, passages, max_sentences=1):
    """Quote the best-matching sentences, one per passage where possible."""
    ranked = score_sentences(question, passages)
    if not ranked or ranked[0]["score"] < MIN_ANSWER_SCORE:
        return {
            "answer": "The corpus does not appear to answer this question.",
            "answerable": False,
            "mode": "extractive",
            "citations": [],
        }

    chosen = []
    seen_chunks = set()
    for item in ranked:
        if item["chunk_id"] in seen_chunks:
            continue
        chosen.append(item)
        seen_chunks.add(item["chunk_id"])
        if len(chosen) >= max_sentences:
            break

    chosen.sort(key=lambda item: (item["chunk_id"], item["position"]))
    answer = " ".join(_with_context(item, passages) for item in chosen)
    citations = [
        {
            "chunk_id": item["chunk_id"],
            "doc_id": item["doc_id"],
            "title": item["title"],
            "url": item["url"],
            "quote": item["sentence"],
            "score": item["score"],
        }
        for item in chosen
    ]
    return {
        "answer": answer,
        "answerable": True,
        "mode": "extractive",
        "citations": citations,
    }


def _with_context(item, passages):
    """Prepend the previous sentence when the answer starts with a pronoun.

    "It was introduced by Sergey Ioffe ..." is not an answer on its own; the
    reader needs the sentence before it to know what "it" is. Quoting both keeps
    the answer self-contained without rewriting the source.
    """
    if not item["sentence"].lower().startswith(ANAPHORA):
        return item["sentence"]
    passage = next((p for p in passages if p["chunk_id"] == item["chunk_id"]), None)
    if passage is None:
        return item["sentence"]
    sentences = split_sentences(passage["text"])
    if item["position"] == 0 or item["position"] >= len(sentences):
        return item["sentence"]
    return sentences[item["position"] - 1] + " " + item["sentence"]


def ollama_answer(question, passages, model="qwen2.5:0.5b-instruct",
                  host="http://localhost:11434", timeout=120):
    """Ask a locally served model (Ollama) to answer from the passages."""
    numbered = "\n\n".join(
        "[%d] %s" % (i + 1, p["text"]) for i, p in enumerate(passages)
    )
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.0},
        "messages": [
            {"role": "user", "content": PROMPT.format(passages=numbered, question=question)}
        ],
    }
    request = urllib.request.Request(
        host.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as exc:
        raise SystemExit(
            "could not reach a local Ollama server at %s (%s).\n"
            "Start it with `ollama serve` and pull a model, or use the default "
            "extractive generator." % (host, exc)
        )
    text = body.get("message", {}).get("content", "").strip()
    return {
        "answer": text,
        "answerable": bool(text) and "does not answer this" not in text.lower(),
        "mode": "ollama:%s" % model,
        "citations": [
            {"chunk_id": p["chunk_id"], "doc_id": p.get("doc_id"),
             "title": p.get("title"), "url": p.get("url"), "quote": None, "score": None}
            for p in passages
        ],
    }


def answer(question, passages, generator="extractive", **kwargs):
    if generator == "extractive":
        return extractive_answer(question, passages, **kwargs)
    if generator == "ollama":
        return ollama_answer(question, passages, **kwargs)
    raise SystemExit("unknown generator: %s" % generator)
