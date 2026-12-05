#!/usr/bin/env python3
"""
Export the 22 trained HMMs (chr*/Model_3.pkl of the original analysis) to the JSON
parameter files shipped in src/segmentometools/data/hg19/models/.

For every chromosome folder chr1 ... chr22 under --models-dir this script:

  1. loads chrN/Model_3.pkl WITHOUT needing the original 1,000-line class code
     (the classes are replaced by empty stand-ins while unpickling; only the stored
     numbers are read),
  2. writes <out-dir>/models/hg19/chrN.json with every parameter the decoder needs,
     at full float precision (Python's float repr round-trips exactly),
  3. reloads that JSON and checks every number is bit-identical to the pickle,
  4. (unless --no-reference) writes <out-dir>/reference/chrN_GSM5652222.npz with the
     training features (T x 4) and the Viterbi states stored in the pickle. These are
     the reference for dev/verify_features.py.

Nothing in --models-dir is modified.

Usage:
    python3 export_models.py --models-dir /path/to/models --out-dir exported
Requires: numpy (same major version as the one used to create the pickles is safest).
"""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

CHROMS = [f"chr{i}" for i in range(1, 23)]
PICKLE_NAME = "Model_3.pkl"
TRAINING_SAMPLE = "GSM5652222"

# State order after the original _sort_states_by_methylation (index 0, 1, 2).
# Original labels -> labels used by the new software.
STATE_NAMES = ["unmethylated", "transition", "methylated"]
ORIGINAL_STATE_NAMES = ["hypomethylated stable", "transition boundary",
                        "hypermethylated stable"]

# Feature column order of the original X matrix.
FEATURE_COLUMNS = ["methylation_fraction", "entropy", "local_cpg_corr", "num_cpg"]


# --------------------------------------------------------------------------- #
# Unpickling without the original class definitions
# --------------------------------------------------------------------------- #
class _StandIn:
    """Empty object that receives the pickled attribute dictionary."""


class _ModelUnpickler(pickle.Unpickler):
    ORIGINAL_CLASSES = {"MAPGaussianHMM", "MAPBetaGaussianHMM"}

    def find_class(self, module, name):
        if name in self.ORIGINAL_CLASSES:
            return _StandIn
        return super().find_class(module, name)


def load_model(path: Path):
    with open(path, "rb") as fh:
        model = _ModelUnpickler(fh).load()
    if not isinstance(model, _StandIn):
        raise TypeError(f"{path}: unexpected pickled object of type {type(model)}")
    return model.__dict__


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Parameter extraction
# --------------------------------------------------------------------------- #
REQUIRED = ["startprob_", "transmat_", "beta_alpha_", "beta_beta_", "pi0_", "pi1_",
            "entropy_pi0_", "gamma_shape_", "gamma_scale_", "poisson_lambda_"]


def as_list(arr):
    """numpy array -> nested list of Python floats (exact, no rounding)."""
    return np.asarray(arr, dtype=np.float64).tolist()


def scalar(x):
    """numpy or Python scalar -> plain Python int/float (None stays None)."""
    if x is None:
        return None
    return x.item() if hasattr(x, "item") else x


def build_parameter_dict(attrs: dict, chrom: str, pkl: Path) -> dict:
    missing = [k for k in REQUIRED if k not in attrs]
    if missing:
        raise KeyError(f"{pkl}: missing attributes {missing}")

    n_states = int(attrs.get("n_states", 3))
    if n_states != 3:
        raise ValueError(f"{pkl}: expected 3 states, found {n_states}")

    beta_a = np.asarray(attrs["beta_alpha_"], dtype=np.float64)   # (3, 2)
    beta_b = np.asarray(attrs["beta_beta_"], dtype=np.float64)    # (3, 2)
    pi0 = np.asarray(attrs["pi0_"], dtype=np.float64)             # (3, 2)
    pi1 = np.asarray(attrs["pi1_"], dtype=np.float64)             # (3, 2)
    for name, arr in [("beta_alpha_", beta_a), ("beta_beta_", beta_b),
                      ("pi0_", pi0), ("pi1_", pi1)]:
        if arr.shape != (3, 2):
            raise ValueError(f"{pkl}: {name} has shape {arr.shape}, expected (3, 2)")

    history = [float(x) for x in attrs.get("loglik_history", [])]
    max_iter = attrs.get("max_iter")

    return {
        "format_version": 1,
        "chrom": chrom,
        "genome": "hg19",
        "trained_on": TRAINING_SAMPLE,
        "source_file": {"name": f"{chrom}/{PICKLE_NAME}", "sha256": sha256(pkl)},
        "states": STATE_NAMES,
        "original_state_names": ORIGINAL_STATE_NAMES,
        "start_prob": as_list(attrs["startprob_"]),
        "transition_matrix": as_list(attrs["transmat_"]),
        "emissions": {
            # column 0 of the original (3, 2) arrays
            "methylation_fraction": {
                "distribution": "zero_one_inflated_beta",
                "p_zero": as_list(pi0[:, 0]),
                "p_one": as_list(pi1[:, 0]),
                "alpha": as_list(beta_a[:, 0]),
                "beta": as_list(beta_b[:, 0]),
            },
            # column 1 of the original (3, 2) arrays; the value is modelled after (x + 1) / 2
            "local_cpg_correlation": {
                "distribution": "zero_one_inflated_beta",
                "input_transform": "(x + 1) / 2",
                "p_zero": as_list(pi0[:, 1]),
                "p_one": as_list(pi1[:, 1]),
                "alpha": as_list(beta_a[:, 1]),
                "beta": as_list(beta_b[:, 1]),
            },
            "read_pattern_entropy": {
                "distribution": "zero_inflated_gamma",
                "p_zero": as_list(attrs["entropy_pi0_"]),
                "shape": as_list(np.ravel(attrs["gamma_shape_"])),
                "scale": as_list(np.ravel(attrs["gamma_scale_"])),
            },
            "cpg_count": {
                "distribution": "poisson",
                "lambda": as_list(attrs["poisson_lambda_"]),
            },
        },
        "training": {
            "max_iter": None if max_iter is None else int(max_iter),
            "tol_relative_loglik": scalar(attrs.get("tol")),
            "random_state": scalar(attrs.get("random_state")),
            "alpha_transition": as_list(attrs["alpha_transition"])
            if "alpha_transition" in attrs else None,
            "beta_prior": scalar(attrs.get("beta_prior")),
            "gamma_prior": scalar(attrs.get("gamma_prior")),
            "n_iterations": len(history),
            "final_loglik": float(attrs["loglik_"]) if "loglik_" in attrs else None,
            "loglik_history": history,
        },
    }


# --------------------------------------------------------------------------- #
# Round-trip check: JSON values must be bit-identical to the pickle
# --------------------------------------------------------------------------- #
def check_round_trip(json_path: Path, attrs: dict):
    p = json.loads(json_path.read_text())
    e = p["emissions"]
    pairs = [
        ("startprob_", p["start_prob"], attrs["startprob_"]),
        ("transmat_", p["transition_matrix"], attrs["transmat_"]),
        ("pi0_[:,0]", e["methylation_fraction"]["p_zero"], np.asarray(attrs["pi0_"])[:, 0]),
        ("pi1_[:,0]", e["methylation_fraction"]["p_one"], np.asarray(attrs["pi1_"])[:, 0]),
        ("beta_alpha_[:,0]", e["methylation_fraction"]["alpha"], np.asarray(attrs["beta_alpha_"])[:, 0]),
        ("beta_beta_[:,0]", e["methylation_fraction"]["beta"], np.asarray(attrs["beta_beta_"])[:, 0]),
        ("pi0_[:,1]", e["local_cpg_correlation"]["p_zero"], np.asarray(attrs["pi0_"])[:, 1]),
        ("pi1_[:,1]", e["local_cpg_correlation"]["p_one"], np.asarray(attrs["pi1_"])[:, 1]),
        ("beta_alpha_[:,1]", e["local_cpg_correlation"]["alpha"], np.asarray(attrs["beta_alpha_"])[:, 1]),
        ("beta_beta_[:,1]", e["local_cpg_correlation"]["beta"], np.asarray(attrs["beta_beta_"])[:, 1]),
        ("entropy_pi0_", e["read_pattern_entropy"]["p_zero"], attrs["entropy_pi0_"]),
        ("gamma_shape_", e["read_pattern_entropy"]["shape"], np.ravel(attrs["gamma_shape_"])),
        ("gamma_scale_", e["read_pattern_entropy"]["scale"], np.ravel(attrs["gamma_scale_"])),
        ("poisson_lambda_", e["cpg_count"]["lambda"], attrs["poisson_lambda_"]),
    ]
    for name, from_json, original in pairs:
        a = np.asarray(from_json, dtype=np.float64)
        b = np.asarray(original, dtype=np.float64)
        if a.shape != b.shape or not np.array_equal(a, b):
            raise AssertionError(f"{json_path.name}: {name} differs after JSON round trip")


# --------------------------------------------------------------------------- #
# Test reference: training features and stored Viterbi states
# --------------------------------------------------------------------------- #
def write_reference(attrs: dict, chrom: str, out: Path):
    if "_training_data" not in attrs:
        print(f"  {chrom}: no _training_data in pickle, reference skipped")
        return None
    features = np.asarray(attrs["_training_data"], dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != 4:
        raise ValueError(f"{chrom}: _training_data has shape {features.shape}, expected (T, 4)")
    arrays = {"features": features,
              "feature_columns": np.array(FEATURE_COLUMNS)}
    if "states_" in attrs:
        states = np.asarray(attrs["states_"], dtype=np.int64)
        if states.shape[0] != features.shape[0]:
            raise ValueError(f"{chrom}: states_ length {states.shape[0]} != {features.shape[0]} windows")
        arrays["viterbi_states"] = states
    np.savez_compressed(out, **arrays)
    return features.shape[0]


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", required=True, type=Path,
                    help="folder that contains chr1/ ... chr22/, each with Model_3.pkl")
    ap.add_argument("--out-dir", default=Path("exported"), type=Path,
                    help="output folder (default: ./exported)")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip writing the training-feature test reference")
    args = ap.parse_args()

    model_out = args.out_dir / "models" / "hg19"
    ref_out = args.out_dir / "reference"
    model_out.mkdir(parents=True, exist_ok=True)
    if not args.no_reference:
        ref_out.mkdir(parents=True, exist_ok=True)

    failures = []
    for chrom in CHROMS:
        pkl = args.models_dir / chrom / PICKLE_NAME
        if not pkl.is_file():
            failures.append(f"{chrom}: {pkl} not found")
            print(f"  {chrom}: MISSING {pkl}")
            continue
        try:
            attrs = load_model(pkl)
            params = build_parameter_dict(attrs, chrom, pkl)
            json_path = model_out / f"{chrom}.json"
            json_path.write_text(json.dumps(params, indent=2) + "\n")
            check_round_trip(json_path, attrs)
            msg = f"  {chrom}: parameters OK ({params['training']['n_iterations']} EM iterations)"
            if not args.no_reference:
                n = write_reference(attrs, chrom,
                                    ref_out / f"{chrom}_{TRAINING_SAMPLE}.npz")
                if n is not None:
                    msg += f", reference {n:,} windows"
            print(msg)
        except Exception as exc:  # report and continue with the other chromosomes
            failures.append(f"{chrom}: {exc}")
            print(f"  {chrom}: FAILED - {exc}")

    print()
    if failures:
        print(f"{len(failures)} chromosome(s) failed:")
        for f in failures:
            print("   ", f)
        sys.exit(1)
    print(f"All 22 chromosomes exported to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
