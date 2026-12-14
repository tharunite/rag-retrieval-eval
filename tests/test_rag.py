"""Tests for the parts that are easy to break silently.

    python3 -m unittest discover -s tests -v
"""

import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.bm25 import BM25
from rag.chunking import chunk_document
from rag.corpus import Document, load_corpus
from rag.evaluate import gold_chunk_ids, load_questions
from rag.generate import extractive_answer
from rag.hybrid import reciprocal_rank_fusion
from rag.text import normalise_whitespace, tokenize


class ChunkingTest(unittest.TestCase):
    def setUp(self):
        text = (
            "First paragraph sentence one. First paragraph sentence two is longer and has more words in it.\n\n"
            "Second paragraph starts here. It also has two sentences. The second one is short.\n\n"
            + " ".join("word%d" % i for i in range(400))
        )
        self.doc = Document("d1", "Doc One", "http://example.com", text)

    def test_every_chunk_is_non_empty_and_ids_unique(self):
        chunks = chunk_document(self.doc)
        self.assertTrue(chunks)
        self.assertTrue(all(c.text for c in chunks))
        self.assertEqual(len(chunks), len({c.chunk_id for c in chunks}))

    def test_chunks_respect_the_token_target(self):
        chunks = chunk_document(self.doc, target_tokens=60, overlap_tokens=15, hard_max_tokens=80)
        for chunk in chunks:
            self.assertLessEqual(len(tokenize(chunk.text, remove_stopwords=False)), 80)

    def test_chunk_text_matches_its_offsets(self):
        chunks = chunk_document(self.doc)
        for chunk in chunks:
            self.assertEqual(normalise_whitespace(self.doc.text[chunk.start : chunk.end]), chunk.text)

    def test_overlap_means_neighbouring_chunks_share_text(self):
        chunks = chunk_document(self.doc, target_tokens=40, overlap_tokens=20)
        first_words = set(chunks[0].text.split())
        second_words = set(chunks[1].text.split())
        self.assertTrue(first_words & second_words)


class BM25Test(unittest.TestCase):
    def test_ranks_the_obvious_document_first(self):
        texts = [
            "the transformer uses self attention over tokens",
            "principal component analysis uses singular value decomposition",
            "bm25 ranks documents by term frequency and document length",
        ]
        index = BM25(["a", "b", "c"], texts)
        self.assertEqual(index.search("singular value decomposition", k=1)[0][0], "b")
        self.assertEqual(index.search("bm25 document length", k=1)[0][0], "c")

    def test_unseen_terms_score_nothing(self):
        index = BM25(["a"], ["short text about vectors"])
        self.assertEqual(index.search("zzzz", k=5), [])


class FusionTest(unittest.TestCase):
    def test_document_ranked_by_both_lists_wins(self):
        fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
        self.assertEqual(fused[0][0], "b")

    def test_fusion_scores_are_positive_and_sorted(self):
        fused = reciprocal_rank_fusion([["a"], ["b", "c"]])
        scores = [s for _, s in fused]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(s > 0 for s in scores))


class EvaluationLabelsTest(unittest.TestCase):
    """The labelled set must stay usable if chunking changes."""

    @classmethod
    def setUpClass(cls):
        cls.corpus = os.path.join(ROOT, "corpus")
        if not os.path.isdir(cls.corpus):
            raise unittest.SkipTest("corpus not present")
        from rag.chunking import chunk_corpus

        cls.chunks = chunk_corpus(load_corpus(cls.corpus))
        cls.questions = load_questions(os.path.join(ROOT, "eval", "questions.jsonl"))

    def test_every_question_maps_to_at_least_one_chunk(self):
        for question in self.questions:
            self.assertTrue(
                gold_chunk_ids(self.chunks, question),
                "no chunk contains the gold quote for %s" % question["id"],
            )

    def test_labels_are_unique_and_typed(self):
        ids = [q["id"] for q in self.questions]
        self.assertEqual(len(ids), len(set(ids)))
        for question in self.questions:
            self.assertIn(question["type"], {"lexical", "paraphrase"})


class ExtractiveGeneratorTest(unittest.TestCase):
    def test_quotes_the_passage_that_answers_the_question(self):
        passages = [
            {"chunk_id": "d1::000", "doc_id": "d1", "title": "T", "url": "u",
             "text": "The quick brown fox jumps. PCA was invented in 1901 by Karl Pearson."},
            {"chunk_id": "d2::000", "doc_id": "d2", "title": "U", "url": "v",
             "text": "Unrelated text about weather and rain."},
        ]
        result = extractive_answer("Who invented PCA and when?", passages)
        self.assertTrue(result["answerable"])
        self.assertIn("Karl Pearson", result["answer"])
        self.assertEqual(result["citations"][0]["chunk_id"], "d1::000")

    def test_abstains_when_nothing_matches(self):
        passages = [{"chunk_id": "d1::000", "doc_id": "d1", "title": "T", "url": "u",
                     "text": "Unrelated text about weather and rain."}]
        result = extractive_answer("Who invented PCA and when?", passages)
        self.assertFalse(result["answerable"])


if __name__ == "__main__":
    unittest.main()
