"""Embed the chunk set in slices, so the work fits inside short CPU budgets.

    python3 scripts/build_dense.py --budget 85     # repeat until it prints "done"

Each slice is saved as index/parts/part_XXXX.npy. When every slice exists they
are concatenated into index/dense_vectors.npy.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.dense import DenseIndex  # noqa: E402
from rag.pipeline import load_chunks  # noqa: E402

SLICE = 250


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default=os.path.join(ROOT, "index"))
    parser.add_argument("--cache-dir", default=os.path.join(ROOT, ".model_cache"))
    parser.add_argument("--budget", type=float, default=85.0)
    args = parser.parse_args()

    chunks = load_chunks(args.index)
    parts_dir = os.path.join(args.index, "parts")
    os.makedirs(parts_dir, exist_ok=True)
    starts = list(range(0, len(chunks), SLICE))
    start_time = time.time()

    index = None
    for start in starts:
        path = os.path.join(parts_dir, "part_%05d.npy" % start)
        if os.path.exists(path):
            continue
        if time.time() - start_time > args.budget:
            break
        if index is None:
            index = DenseIndex(cache_dir=args.cache_dir)
        block = chunks[start : start + SLICE]
        vectors = index.build([c.text for c in block])
        np.save(path, vectors)
        print("embedded %d/%d chunks (%.0fs)" % (
            min(start + SLICE, len(chunks)), len(chunks), time.time() - start_time), flush=True)

    missing = [s for s in starts if not os.path.exists(os.path.join(parts_dir, "part_%05d.npy" % s))]
    if missing:
        print("remaining slices: %d of %d (rerun this script)" % (len(missing), len(starts)))
        return

    blocks = [np.load(os.path.join(parts_dir, "part_%05d.npy" % s)) for s in starts]
    vectors = np.concatenate(blocks, axis=0)
    np.save(os.path.join(args.index, "dense_vectors.npy"), vectors)
    with open(os.path.join(args.index, "dense_meta.json"), "w") as fh:
        json.dump({"model": DenseIndex.__module__ and "BAAI/bge-small-en-v1.5",
                   "dim": int(vectors.shape[1]), "rows": int(vectors.shape[0])}, fh)
    print("done: dense_vectors.npy %s" % (vectors.shape,))


if __name__ == "__main__":
    main()
