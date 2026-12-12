"""Reproducible, bounded bootstrap comparisons on the bundled WDBC dataset."""
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer

FEATURES = ("radius", "texture", "perimeter", "area", "smoothness", "compactness",
            "concavity", "concave points", "symmetry", "fractal dimension")
BLOCK = 250
LIMIT = 20000
WORKERS = min(4, max(1, int(os.getenv("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))))


@lru_cache(maxsize=1)
def dataset():
    d = load_breast_cancer()
    if list(d.feature_names[:10]) != ["mean " + f for f in FEATURES] or list(d.target_names) != ["malignant", "benign"]:
        raise RuntimeError("Unexpected dataset schema")
    x = np.ascontiguousarray(d.data[:, :10], dtype="<f8")
    y = d.target.astype("u1")
    digest = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
    return x, y, digest


def catalog():
    x, y, digest = dataset()
    return {"name": "Wisconsin Diagnostic Breast Cancer", "source": "https://doi.org/10.24432/C5DW2B",
            "features": list(FEATURES), "rows": len(x), "sha256": digest,
            "groups": {"malignant": int(sum(y == 0)), "benign": int(sum(y == 1))},
            "sklearn": sklearn.__version__, "numpy": np.__version__}


def groups(feature):
    x, y, _ = dataset()
    values = x[:, FEATURES.index(feature)]
    return values[y == 0], values[y == 1]


def bootstrap(a, b, draws, seed, workers, *, reference=False):
    """Fixed streams per block make scheduling irrelevant to the result."""
    if not 250 <= draws <= LIMIT or not 0 <= seed < 2**32 or not 1 <= workers <= 4:
        raise ValueError("Outside compute budget")
    def one(start):
        size = min(BLOCK, draws - start)
        rng = np.random.default_rng([seed, start])
        i = rng.integers(len(a), size=(size, len(a)))
        j = rng.integers(len(b), size=(size, len(b)))
        if reference:
            return np.array([a[u].mean() - b[v].mean() for u, v in zip(i, j)])
        return a[i].mean(axis=1) - b[j].mean(axis=1)
    offsets = range(0, draws, BLOCK)
    if workers == 1:
        return np.concatenate([one(k) for k in offsets])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.concatenate(list(pool.map(one, offsets)))


def compare(feature, draws=5000, seed=42, workers=WORKERS):
    if workers > WORKERS:
        raise ValueError("Worker count exceeds allocation")
    a, b = groups(feature)
    start = time.perf_counter()
    deltas = bootstrap(a, b, draws, seed, workers)
    elapsed = (time.perf_counter() - start) * 1000
    edges = np.histogram_bin_edges(np.concatenate([a, b]), bins=24)
    def summary(values):
        return {"n": len(values), "mean": float(values.mean()),
                "hist": np.histogram(values, bins=edges)[0].tolist()}
    return {"feature": feature, "draws": draws, "seed": seed, "workers": workers,
            "malignant": summary(a), "benign": summary(b), "edges": edges.tolist(),
            "difference": float(a.mean() - b.mean()), "ci": np.percentile(deltas, [2.5, 97.5]).tolist(),
            "method": "Within-group percentile bootstrap, 95% interval, malignant minus benign",
            "bootstrap_ms": round(elapsed, 2), "dataset": catalog()}
