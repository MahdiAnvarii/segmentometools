#!/usr/bin/env python3
"""
Compare segmentometools features and Viterbi states with those stored in the original
model objects for the training sample GSM5652222 (reference files written by
dev/export_models.py: <dir>/chrN_GSM5652222.npz). Every value must be identical.

Usage:
    python3 dev/verify_features.py GSM5652222_Oligodendrocytes-Z0000042N.pat.gz exported/reference
Exit code 0 = identical.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from segmentometools.features import FEATURE_NAMES, window_features  # noqa: E402
from segmentometools.hmm import decode, load_models                  # noqa: E402
from segmentometools.pat import read_pat                             # noqa: E402
from segmentometools.reference import AUTOSOMES, GRID_START, load_reference  # noqa: E402


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    pat, ref_dir = sys.argv[1], Path(sys.argv[2])
    chroms = [c for c in AUTOSOMES if (ref_dir / f"{c}_GSM5652222.npz").is_file()]
    reference, models = load_reference(chroms), load_models(chroms)
    ok = True
    for reads in read_pat(pat, chroms):
        chrom = reads.chrom
        expected = np.load(ref_dir / f"{chrom}_GSM5652222.npz")
        _, X = window_features(reads, reference[chrom], GRID_START[chrom])
        if X.shape != expected["features"].shape:
            print(f"{chrom}: {X.shape[0]:,} windows, expected {expected['features'].shape[0]:,}")
            ok = False
            continue
        problems = [f"{name}: {np.count_nonzero(X[:, j] != expected['features'][:, j]):,} differ"
                    for j, name in enumerate(FEATURE_NAMES)
                    if not np.array_equal(X[:, j], expected["features"][:, j])]
        if "viterbi_states" in expected.files:
            n = np.count_nonzero(decode(models[chrom], X) != expected["viterbi_states"])
            if n:
                problems.append(f"states: {n:,} differ")
        print(f"{chrom}: " + ("; ".join(problems) if problems else f"identical ({X.shape[0]:,} windows)"))
        ok = ok and not problems
    print("IDENTICAL" if ok else "DIFFERENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
