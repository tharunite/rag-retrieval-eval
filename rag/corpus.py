"""Loading the document set.

Each file in corpus/ is plain text with a four-line header (title, source URL,
licence, retrieval date) followed by a blank line and the article body. The
header is metadata only; retrieval runs over the body.
"""

import json
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    url: str
    text: str


def parse_document(doc_id, raw):
    """Split the on-disk file into its header fields and body."""
    header, _, body = raw.partition("\n\n")
    fields = {}
    for line in header.splitlines():
        key, _, value = line.partition(": ")
        fields[key.strip().upper()] = value.strip()
    return Document(
        doc_id=doc_id,
        title=fields.get("TITLE", doc_id),
        url=fields.get("SOURCE", ""),
        text=body.strip(),
    )


def load_corpus(corpus_dir):
    """Load every .txt file in corpus_dir, sorted by doc_id for reproducibility."""
    docs = []
    for name in sorted(os.listdir(corpus_dir)):
        if not name.endswith(".txt"):
            continue
        doc_id = name[:-4]
        with open(os.path.join(corpus_dir, name), encoding="utf-8") as fh:
            docs.append(parse_document(doc_id, fh.read()))
    if not docs:
        raise SystemExit("no documents found in %s" % corpus_dir)
    return docs


def load_manifest(corpus_dir):
    path = os.path.join(corpus_dir, "manifest.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return {m["doc_id"]: m for m in json.load(fh)}
