"""Build the document set for this project from Wikipedia.

The corpus is a fixed list of English Wikipedia articles about machine learning
and information retrieval. Articles are fetched as plain text through the
MediaWiki API and stored one file per document under corpus/, with title, source
URL and licence in the header.

Usage:
    python3 scripts/fetch_corpus.py --budget 90 [--delay 0.7]

Resumable: documents already on disk are skipped, so the script can be run
repeatedly under a wall-clock budget.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse

TITLES = """Transformer (deep learning architecture)|Attention (machine learning)|BERT|Large language model|Word2vec|Tf–idf|Okapi BM25|Vector database|Retrieval-augmented generation|Cosine similarity|Latent semantic analysis|Support vector machine|Random forest|Gradient boosting|Logistic regression|k-means clustering|Principal component analysis|Convolutional neural network|Recurrent neural network|Long short-term memory|Gated recurrent unit|Backpropagation|Gradient descent|Stochastic gradient descent|Adam (optimization algorithm)|Regularization (mathematics)|Dropout (neural networks)|Batch normalization|Layer normalization|Softmax function|Cross-entropy|Overfitting|Bias–variance tradeoff|Precision and recall|F-score|Receiver operating characteristic|Confusion matrix|k-nearest neighbors algorithm|Decision tree learning|Naive Bayes classifier|Hidden Markov model|Conditional random field|Word embedding|Byte pair encoding|Perplexity|Beam search|Mixture of experts|Reinforcement learning|Q-learning|Policy gradient method|Proximal policy optimization|Markov decision process|Monte Carlo tree search|AlphaGo|Diffusion model|Generative adversarial network|Variational autoencoder|Autoencoder|Contrastive learning|Self-supervised learning|Hierarchical navigable small world|Faiss|Inverted index|PageRank|Levenshtein distance|Named-entity recognition|Sentiment analysis|Machine translation|Speech recognition|Recommender system|Collaborative filtering|Learning to rank|Normalized discounted cumulative gain|Mean reciprocal rank|Information retrieval|Apache Lucene|Elasticsearch""".split("|")

UA = "rag-qa-portfolio-project/1.0 (educational student project)"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "corpus")


def slugify(title):
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def fetch(title, delay):
    url = (
        "https://en.wikipedia.org/w/api.php?action=query&format=json&formatversion=2"
        "&prop=extracts&explaintext=1&redirects=1&exlimit=1&titles="
        + urllib.parse.quote(title)
    )
    for attempt in range(3):
        out = subprocess.run(
            ["curl", "-sS", "-A", UA, url], capture_output=True, text=True, timeout=45
        ).stdout
        try:
            return json.loads(out)
        except Exception:
            time.sleep(delay * (attempt + 2))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=90.0, help="seconds to spend fetching")
    ap.add_argument("--delay", type=float, default=0.7, help="pause between requests")
    args = ap.parse_args()

    os.makedirs(CORPUS, exist_ok=True)
    start = time.time()
    manifest = []
    skipped = 0
    for title in dict.fromkeys(TITLES):
        slug = slugify(title)
        path = os.path.join(CORPUS, slug + ".txt")
        if os.path.exists(path) and os.path.getsize(path) > 500:
            head = open(path).read().split("\n")[0]
            manifest.append(
                {
                    "doc_id": slug,
                    "title": head[len("TITLE: "):],
                    "url": "https://en.wikipedia.org/wiki/"
                    + urllib.parse.quote(head[len("TITLE: "):].replace(" ", "_")),
                    "chars": os.path.getsize(path),
                }
            )
            continue
        if time.time() - start > args.budget:
            skipped += 1
            continue
        data = fetch(title, args.delay)
        pages = (data or {}).get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing") or not pages[0].get("extract"):
            print("MISSING:", title, flush=True)
            continue
        page = pages[0]
        text = page["extract"].strip()
        url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(
            page["title"].replace(" ", "_")
        )
        with open(path, "w") as fh:
            fh.write(
                "TITLE: %s\nSOURCE: %s\nLICENSE: CC BY-SA 4.0 (Wikipedia contributors)\n"
                "RETRIEVED: 2026-12-14\n\n%s\n" % (page["title"], url, text)
            )
        manifest.append(
            {"doc_id": slug, "title": page["title"], "url": url, "chars": len(text)}
        )
        time.sleep(args.delay)

    manifest = sorted({m["doc_id"]: m for m in manifest}.values(), key=lambda m: m["doc_id"])
    with open(os.path.join(CORPUS, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(
        "documents on disk: %d  chars: %d  deferred: %d"
        % (len(manifest), sum(m["chars"] for m in manifest), skipped)
    )


if __name__ == "__main__":
    sys.exit(main())
