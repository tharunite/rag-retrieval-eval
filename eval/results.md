# Retrieval evaluation

Run on 2026-12-14 16:53.
50 labelled questions over 1785 chunks from 69 documents. Relevance is passage level: a retrieved chunk counts if it contains the labelled gold quote.

## Overall

| system | recall@1 | recall@3 | recall@5 | MRR@10 |
|---|---|---|---|---|
| bm25 | 0.680 | 0.800 | 0.860 | 0.757 |
| dense | 0.420 | 0.720 | 0.720 | 0.564 |
| hybrid | 0.540 | 0.740 | 0.860 | 0.653 |
| hybrid+rerank | 0.760 | 0.840 | 0.900 | 0.815 |

## Split by question type

| system | type | n | recall@5 | MRR@10 |
|---|---|---|---|---|
| bm25 | lexical | 38 | 0.895 | 0.794 |
| bm25 | paraphrase | 12 | 0.750 | 0.639 |
| dense | lexical | 38 | 0.816 | 0.669 |
| dense | paraphrase | 12 | 0.417 | 0.231 |
| hybrid | lexical | 38 | 0.947 | 0.734 |
| hybrid | paraphrase | 12 | 0.583 | 0.397 |
| hybrid+rerank | lexical | 38 | 0.947 | 0.866 |
| hybrid+rerank | paraphrase | 12 | 0.750 | 0.654 |

## Questions the best system did not get into the top 5

- `q04` (paraphrase) rank=None gold=transformer-deep-learning-architecture top1=recommender-system :: Why does handling very long inputs become expensive in a self-attention model?
- `q08` (paraphrase) rank=None gold=cosine-similarity top1=cosine-similarity :: How do you compare two vectors when direction matters more than magnitude?
- `q22` (lexical) rank=None gold=softmax-function top1=softmax-function :: What role does temperature play in the softmax function?
- `q31` (lexical) rank=7 gold=retrieval-augmented-generation top1=retrieval-augmented-generation :: How does retrieval-augmented generation use retrieved documents?
- `q32` (paraphrase) rank=7 gold=large-language-model top1=large-language-model :: What do scaling laws predict about model performance as size grows?
