"""Tokenisation and light normalisation.

Both retrievers share one tokeniser so that the lexical and semantic runs see
the same vocabulary. The stemmer is deliberately crude: it only strips common
English suffixes and leaves anything ambiguous alone. BM25 tolerates that (it is
a bag-of-words ranker), and it keeps the code short enough to read.
"""

import re

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a an and any are as at be been being by can could did do does for from had has have how
    if in into is it its may might must no not of on or should than that the their them then
    there these they this those to was were what when where which who whom why will with
    without would""".split()
)

# ordered longest-first so "ations" is tried before "s"
_SUFFIXES = (
    "ational", "ations", "ation", "ically", "ments", "ment", "ings", "ing",
    "ies", "ied", "ers", "est", "ed", "es", "ly", "s",
)


def stem(word):
    """Strip one common suffix, keeping words long enough to stay meaningful."""
    if len(word) <= 4:
        return word
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            if suffix == "ies":
                return word[: -len(suffix)] + "y"
            return word[: -len(suffix)]
    return word


def tokenize(text, remove_stopwords=True, do_stem=True):
    """Lowercase word tokens, with optional stopword removal and stemming."""
    tokens = TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if do_stem:
        tokens = [stem(t) for t in tokens]
    return tokens


def normalise_whitespace(text):
    """Collapse all runs of whitespace to single spaces (used for span matching)."""
    return re.sub(r"\s+", " ", text).strip()
