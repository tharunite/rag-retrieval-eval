# Retrieval-augmented QA over a small document set, with a retrieval evaluation

A question answering system that runs entirely on a laptop CPU with no API key. It
indexes 69 Wikipedia articles about machine learning, retrieves the passages that
answer a question, and either quotes the answer sentence with its source or hands
the passages to a local model. The part I spent most of the effort on is the
retrieval evaluation: 50 hand-written questions with their gold passages, scored
with recall@k and MRR.

## Measured results

50 questions, 1,785 chunks from 69 documents. Relevance is passage level: a
retrieved chunk counts if it contains the labelled gold quote.

| system | recall@1 | recall@3 | recall@5 | MRR@10 |
|---|---|---|---|---|
| BM25 (lexical) | 0.680 | 0.800 | 0.860 | 0.757 |
| dense (bge-small-en-v1.5) | 0.420 | 0.720 | 0.720 | 0.564 |
| hybrid (BM25 + dense, RRF) | 0.540 | 0.740 | 0.860 | 0.653 |
| hybrid + cross-encoder rerank | **0.760** | **0.840** | **0.900** | **0.815** |

Split by how the question is phrased:

| system | question type | n | recall@5 | MRR@10 |
|---|---|---|---|---|
| BM25 | lexical | 38 | 0.895 | 0.794 |
| BM25 | paraphrase | 12 | 0.750 | 0.639 |
| dense | lexical | 38 | 0.816 | 0.669 |
| dense | paraphrase | 12 | 0.417 | 0.231 |
| hybrid | lexical | 38 | 0.947 | 0.734 |
| hybrid | paraphrase | 12 | 0.583 | 0.397 |
| hybrid + rerank | lexical | 38 | 0.947 | 0.866 |
| hybrid + rerank | paraphrase | 12 | 0.750 | 0.654 |

Full per-question output is in `eval/results.json`, the readable version in
`eval/results.md`.

## What it actually uses

Nothing here calls a paid API and nothing needs a GPU.

| stage | what runs |
|---|---|
| lexical retrieval | BM25 written from scratch in Python (`rag/bm25.py`), k1=1.2, b=0.75 |
| semantic retrieval | `BAAI/bge-small-en-v1.5`, 33M parameters, 384 dimensions, run locally with onnxruntime through `fastembed` |
| fusion | reciprocal rank fusion, k=60 |
| reranking | `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder, also local onnxruntime |
| answer generation | extractive by default: no language model, it quotes the best sentence from the retrieved passages |
| optional generation | `--generator ollama` sends the passages to a model served by Ollama on localhost |

The extractive default is a deliberate choice, not a placeholder. On the machine I
built this on (1 vCPU, 1 GB RAM) a local instruction-tuned model large enough to
write a clean grounded answer does not fit, and I did not want to ship a
generation path I had never run. The Ollama adapter is implemented and wired into
the CLI, but the numbers in this README are all retrieval numbers, and the answers
shown below are extractive.

## Quickstart

```bash
pip install -r requirements.txt

python3 scripts/fetch_corpus.py            # download the document set (already committed)
python3 scripts/build_index.py             # chunks + dense vectors
python3 scripts/run_eval.py                # the table above, regenerated
python3 scripts/ask.py "what does the BM in Okapi BM25 stand for?"
```

`build_index.py` embeds 1,785 chunks in one go. On a slow single-core machine that
can exceed a couple of minutes, so `scripts/build_dense.py` does the same work in
250-chunk slices and can be re-run until it reports `done`.

## Pipeline

### 1. Corpus

69 English Wikipedia articles on machine learning and information retrieval, saved
as plain text with title, source URL and licence in a header. I picked Wikipedia
because the text is dense with the kind of factual sentences people actually ask
questions about, and because the licence allows redistribution with attribution.

### 2. Chunking (`rag/chunking.py`)

Chunks are built from whole sentences, targeting ~180 tokens, with up to ~40
tokens of overlap between neighbours, and sentences longer than the target are
split on word boundaries.

The reasoning: the embedding model accepts 512 tokens, but a 512-token chunk
averages several topics into one vector, so a single vector stops being a good
match for any one question. Whole sentences matter because a chunk that starts
mid-sentence loses the subject of the answer ("It was introduced by Sergey Ioffe"
is useless without the sentence before it). The overlap exists because answers sit
on paragraph boundaries, and a 40-token overlap puts every such answer fully
inside at least one chunk.

Average chunk: 163 tokens. Largest: 182. That is a real property of this corpus,
not a guess: `index/build_report.json` records it.

### 3. Index

Two indexes over the same chunks:

* an inverted index for BM25 (term to postings list, rebuilt from `chunks.jsonl` in
  well under a second, so it is not persisted);
* a 1,785 x 384 float32 matrix of unit-normalised embeddings, saved as
  `index/dense_vectors.npy`.

Search is exact cosine similarity over that matrix. At this size a brute-force dot
product takes milliseconds, so an approximate index would add moving parts and
change nothing. At a few hundred thousand chunks I would swap in HNSW.

### 4. Retrieval

BM25 and the dense retriever each return their top candidates, and the two ranked
lists are fused with reciprocal rank fusion. I used RRF rather than adding scores
because BM25 scores are unbounded and cosine scores are in [-1, 1]: any weighted
sum needs a calibration step that changes when the corpus changes. RRF only looks
at rank positions, so it needs no tuning.

### 5. Reranking

The top 10 fused candidates go through a cross-encoder, which reads question and
passage together instead of embedding them separately. It is much slower per pair
(about 12 pairs/second on this CPU) and much better at picking the exact passage,
which is why it only sees 10 candidates and not 1,785.

### 6. Generation (`rag/generate.py`)

The default generator scores every sentence in the retrieved passages against the
question, using query-term coverage weighted by inverse document frequency, plus a
small bonus when the sentence has the shape of the expected answer ("when" wants a
year, "who" wants a name), plus a density term so a short precise sentence beats a
long rambling one. It returns the best sentence, prepending the previous sentence
when the answer starts with a pronoun. If the best sentence scores below 0.34 it
abstains and says the corpus does not answer the question.

This cannot invent facts. It also cannot paraphrase, so the answer reads like a
quote, and it sometimes quotes a topically adjacent sentence instead of the answer
sentence. That is the trade-off I accepted for a generation path I could run and
check on this machine.

Example run:

```
Q: Who introduced batch normalization and in which year?
A: In artificial neural networks, batch normalization (also known as batch norm) is a normalization technique used to make training faster and more stable by adjusting the inputs to each layer—re-centering them around zero and re-scaling them to a standard size. It was introduced by Sergey Ioffe and Christian Szegedy in 2015.
Sources:
  [batch-normalization::000] Batch normalization
     https://en.wikipedia.org/wiki/Batch_normalization
Retrieved (hybrid, k=3):
  - batch-normalization::000                      Batch normalization
  - batch-normalization::008                      Batch normalization
  - batch-normalization::003                      Batch normalization
```

```
Q: What does the BM in Okapi BM25 stand for?
A: In information retrieval, Okapi BM25 (BM is an abbreviation of best matching) is a ranking function used by search engines to estimate the relevance of documents to a given search query.
Sources:
  [okapi-bm25::000] Okapi BM25
     https://en.wikipedia.org/wiki/Okapi_BM25
Retrieved (hybrid, k=3):
  - okapi-bm25::000                               Okapi BM25
  - okapi-bm25::004                               Okapi BM25
  - okapi-bm25::003                               Okapi BM25
```

## Evaluation

### How the labels were made

50 questions, written by hand after reading the corpus. Each one stores the
question, the article it comes from, and a short **verbatim gold quote** rather
than a chunk id. Storing the quote means the label survives re-chunking: at
evaluation time the quote is located in whatever chunks contain it. Two questions
happened to have their gold sentence duplicated in a second article (Wikipedia
articles share text), and passage-level relevance handles that correctly.

The set is split by how the question is worded:

* **lexical** (38): the question shares vocabulary with the answer, e.g. "Which
  2017 paper introduced the transformer architecture?"
* **paraphrase** (12): the question avoids the source wording, e.g. "Why does
  handling very long inputs become expensive in a self-attention model?"

That split is the interesting part of the evaluation, because it is where the two
retrievers disagree.

### Metrics

* **recall@k**: fraction of questions where at least one retrieved chunk in the top
  k contains the gold quote.
* **MRR@10**: mean of 1/rank of the first correct chunk, 0 if it is not in the top
  10.

Both are computed by `rag/evaluate.py`; nothing in the table is typed by hand.

### What the numbers say

BM25 is a strong baseline on this corpus. 0.68 recall@1 for a 60-line ranker is
the number I did not expect, and it comes from the corpus: these articles are
dense with distinctive technical terms, and the questions mostly use them.

Dense retrieval alone was worse than BM25 on both splits, and clearly worse on
paraphrase (0.42 recall@5 against 0.75). That is the result I trust least and
understand least. Two plausible causes: a 163-token chunk is long for a
sentence-level similarity model, so the vector is diluted by the rest of the
paragraph, and a 33M-parameter model has limited capacity for the maths-heavy text
in this corpus. The experiment I would run next is smaller chunks (80 tokens) with
the same model, then the same chunking with a larger embedding model, measuring
each separately.

Fusion raised recall@5 (0.72 to 0.86) but lowered recall@1 relative to BM25 (0.54
against 0.68). RRF is happy to promote a chunk that only one retriever ranked
highly, which helps recall and hurts the top slot.

Reranking gave the biggest single gain: recall@1 0.54 to 0.76, MRR 0.65 to 0.82.
That fits the two-stage story: the cheap retrievers get the right document into the
candidate list, and the cross-encoder picks the right passage inside it.

### What the evaluation does not cover

* 50 questions with one labeller (me), so no inter-annotator agreement, and a
  difference of two or three questions moves recall@5 by 4 to 6 points.
* Retrieval only. I did not evaluate answer quality, because the default generator
  is extractive and a fair answer-quality evaluation needs either a human or a
  judge model I did not have.
* One corpus, one domain, English only.
* Gold quotes are short factual sentences. A question whose answer spans a whole
  paragraph would be scored unfairly against a 180-token chunk.

## Where it fails

The five questions the best system did not get into the top 5:

| id | type | what happened |
|---|---|---|
| q04 | paraphrase | "Why does handling very long inputs become expensive in a self-attention model?" retrieved a recommender-system article first. The word "expensive" pulled it away from the transformer article. |
| q08 | paraphrase | Right article (cosine similarity), wrong passage. The gold sentence is the dot-product definition, and the retrieved chunks were the applications section. |
| q22 | lexical | Right article (softmax), wrong passage: temperature is defined in the maths section, which the retrievers ranked below the examples section. |
| q31 | lexical | Correct chunk at rank 7. The RAG article has several near-identical passages about retrievers. |
| q32 | paraphrase | Correct chunk at rank 7. "Scaling laws" is not a phrase the gold passage uses; it says "performance of bigger models". |

Two things this tells me. First, most of my remaining errors are passage selection
inside the right article, not document selection, which is exactly the failure
reranking fixes and why it helped so much. Second, the paraphrase subset is small
(12 questions), so each one is worth 8 points of recall@5; I should grow that split
before drawing conclusions from it.

The generator has its own failure mode. "why do recurrent networks forget long
sequences" retrieves the right articles, but the quoted sentence is about gated
memory in general rather than the vanishing gradient, because the word "forget"
never appears in the source. An extractive reader cannot bridge that gap.

## What I learned

* A lexical baseline is not a strawman. BM25 beat a modern embedding model on this
  corpus, and if I had skipped it I would have reported a worse system and never
  known why.
* Recall and precision move in opposite directions when you fuse. Adding a
  retriever raised recall@5 and lowered recall@1, and which one matters depends on
  how many passages the generator gets to see.
* A reranker is the cheapest quality win in this pipeline. It cost about 12
  pairs/second and bought 0.22 recall@1.
* Labels that store the gold text instead of a chunk id survive re-chunking. I
  re-chunked three times while tuning and never had to redo the annotations.
* My own eval set was the weakest part of the project: 50 questions, one author,
  written while looking at the corpus, which biases them toward the vocabulary the
  retrievers already handle. Writing questions before reading the retrieval code
  would have helped.
* Chunk size is a hyperparameter I set by reasoning, then could not properly test
  for lack of time. "180 tokens because 512 dilutes one idea per vector" is an
  argument, not a measurement, and I should not present it as more than that.

## Repository layout

```
rag/            library code: text, corpus, chunking, bm25, dense, hybrid, rerank, generate, pipeline, evaluate
scripts/        fetch_corpus.py, build_index.py, build_dense.py, run_eval.py, ask.py
corpus/         69 source documents + manifest.json (CC BY-SA 4.0, Wikipedia)
eval/           questions.jsonl (50 labelled questions), results.md, results.json
index/          chunks.jsonl and build_report.json (dense vectors are generated, not committed)
tests/          12 unit tests: chunking invariants, BM25 ranking, RRF, label coverage, extractive answers
```

## Reproducing the numbers

```bash
pip install -r requirements.txt
python3 scripts/build_index.py          # or scripts/build_dense.py repeatedly on a slow CPU
python3 scripts/run_eval.py --candidate-k 10
python3 -m unittest discover -s tests
```

`run_eval.py` reuses the same 50 labels and prints the table above. The reranker is
applied to the top 10 candidates, which is what `--candidate-k 10` sets.

## Licence

Code: MIT. Corpus: the articles are from Wikipedia, CC BY-SA 4.0, with the source
URL and licence recorded in each file header. Models are used through their own
licences (bge-small-en-v1.5: MIT, ms-marco-MiniLM-L-6-v2: Apache-2.0).
