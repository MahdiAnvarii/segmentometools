#!/usr/bin/env python3
"""
Compare models trained with 'segmentometools train' on GSM5652222 with the published
models (which hold the parameters and log-likelihood history of the original training).

Usage:
    segmentometools train GSM5652222_Oligodendrocytes-Z0000042N.pat.gz -o retrained
    python3 dev/verify_training.py retrained

For every chromosome: iterations, log-likelihood history and all parameters, reported
as identical or with the largest relative difference. Exit code 0 = all identical.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from segmentometools.hmm import published_model_dir  # noqa: E402
from segmentometools.reference import AUTOSOMES       # noqa: E402


def flat(p):
    """All parameters of a model as {name: array}."""
    out = {"start_prob": p["start_prob"], "transition_matrix": p["transition_matrix"]}
    for feature, values in p["emissions"].items():
        for key, v in values.items():
            if isinstance(v, list):
                out[f"{feature}.{key}"] = v
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def rel_diff(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if a.size else 0.0


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    published = published_model_dir()
    all_identical = True
    for chrom in AUTOSOMES:
        path = folder / f"{chrom}.json"
        if not path.is_file():
            continue
        new = json.loads(path.read_text())
        old = json.loads((published / f"{chrom}.json").read_text())
        a, b = flat(new), flat(old)
        diffs = {k: rel_diff(a[k], b[k]) for k in b}
        h_new = np.asarray(new["training"]["loglik_history"])
        h_old = np.asarray(old["training"]["loglik_history"])
        same_iter = len(h_new) == len(h_old)
        identical = same_iter and np.array_equal(h_new, h_old) and not any(diffs.values())
        all_identical &= identical
        if identical:
            print(f"{chrom}: identical ({len(h_old)} iterations)")
        else:
            worst = max(diffs, key=diffs.get)
            n = min(len(h_new), len(h_old))
            print(f"{chrom}: iterations {len(h_new)} vs {len(h_old)}; log-likelihood "
                  f"max relative difference {rel_diff(h_new[:n], h_old[:n]):.2e}; "
                  f"parameters max relative difference {diffs[worst]:.2e} ({worst})")
    print("IDENTICAL" if all_identical else "DIFFERENT (see above)")
    sys.exit(0 if all_identical else 1)


if __name__ == "__main__":
    main()
