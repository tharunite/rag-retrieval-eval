"""Splitting documents into retrieval units.

Design notes (the README explains the trade-off in full):

* Chunks are built from whole sentences. Cutting mid-sentence produces passages
  that are useless as evidence, because the answer sentence loses its subject.
* A chunk targets ~180 tokens. The embedding model accepts up to 512, but a
  smaller window keeps one idea per vector, so a vector is not an average of
  five unrelated topics.
* Consecutive chunks share up to ~40 tokens of trailing sentences, so an answer
  that sits on a paragraph boundary is fully inside at least one chunk.
* Sentences longer than the target (formulas, long lists) are hard-split on word
  boundaries so no chunk can blow past the model limit.
"""

import re
from dataclasses import dataclass

from .text import normalise_whitespace, tokenize

SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"(\[])')
PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    url: str
    start: int
    end: int
    text: str
    n_tokens: int


def _units(text, hard_max_tokens):
    """Sentence-sized (start, end) spans, with over-long sentences split on words."""
    spans = []
    offset = 0
    for paragraph in PARAGRAPH_SPLIT.split(text):
        para_start = text.find(paragraph, offset)
        if para_start < 0:
            continue
        offset = para_start + len(paragraph)
        cursor = para_start
        for sentence in SENTENCE_SPLIT.split(paragraph):
            if not sentence.strip():
                cursor += len(sentence)
                continue
            start = text.find(sentence, cursor)
            if start < 0:
                start = cursor
            end = start + len(sentence)
            cursor = end
            if len(tokenize(sentence, remove_stopwords=False)) <= hard_max_tokens:
                spans.append((start, end))
            else:
                words = sentence.split()
                step = max(1, hard_max_tokens - 20)
                for i in range(0, len(words), step):
                    piece = " ".join(words[i : i + step])
                    p_start = text.find(piece, start)
                    if p_start < 0:
                        p_start = start
                    spans.append((p_start, p_start + len(piece)))
    return spans


def chunk_document(doc, target_tokens=180, overlap_tokens=40, hard_max_tokens=300):
    """Greedily pack sentences into chunks of about target_tokens."""
    spans = _units(doc.text, hard_max_tokens)
    counts = [len(tokenize(doc.text[s:e], remove_stopwords=False)) for s, e in spans]

    chunks = []
    i = 0
    while i < len(spans):
        j = i
        total = 0
        while j < len(spans) and (total + counts[j] <= target_tokens or j == i):
            total += counts[j]
            j += 1
        start, end = spans[i][0], spans[j - 1][1]
        body = normalise_whitespace(doc.text[start:end])
        chunks.append(
            Chunk(
                chunk_id="%s::%03d" % (doc.doc_id, len(chunks)),
                doc_id=doc.doc_id,
                title=doc.title,
                url=doc.url,
                start=start,
                end=end,
                text=body,
                n_tokens=total,
            )
        )
        if j >= len(spans):
            break
        # step back over trailing sentences until the overlap budget is used up
        back = j
        carried = 0
        while back - 1 > i and carried + counts[back - 1] <= overlap_tokens:
            back -= 1
            carried += counts[back]
        i = back
    return chunks


def chunk_corpus(docs, target_tokens=180, overlap_tokens=40, hard_max_tokens=300):
    chunks = []
    for doc in docs:
        chunks.extend(
            chunk_document(
                doc,
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
                hard_max_tokens=hard_max_tokens,
            )
        )
    return chunks
