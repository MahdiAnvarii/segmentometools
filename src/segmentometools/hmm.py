"""HMM parameters, model folders, emission log-likelihoods and Viterbi decoding
(Section 2.5 of the paper)."""

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
from scipy.special import betaln
from scipy.stats import gamma as gamma_dist
from scipy.stats import poisson

from .reference import AUTOSOMES

STATES = ["unmethylated", "transition", "methylated"]
PUBLISHED = "published hg19 models (trained on GSM5652222)"

_EPS = 1e-8          # clipping of [0, 1] features; added to inflation probabilities
_BOUND = 1e-6        # features within this distance of 0 or 1 use the inflation terms
_TINY = 1e-300       # added to probabilities before taking logs


@dataclass
class HMM:
    chrom: str
    start_prob: np.ndarray       # (3,)
    transition: np.ndarray       # (3, 3)
    meth_p0: np.ndarray          # zero-and-one-inflated Beta, methylation fraction
    meth_p1: np.ndarray
    meth_alpha: np.ndarray
    meth_beta: np.ndarray
    corr_p0: np.ndarray          # zero-and-one-inflated Beta, local CpG correlation
    corr_p1: np.ndarray
    corr_alpha: np.ndarray
    corr_beta: np.ndarray
    entropy_p0: np.ndarray       # zero-inflated Gamma, entropy
    entropy_shape: np.ndarray
    entropy_scale: np.ndarray
    cpg_lambda: np.ndarray       # Poisson, number of CpGs


def _a(x):
    return np.asarray(x, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Model folders: one <chrom>.json per chromosome
# --------------------------------------------------------------------------- #
def published_model_dir():
    return resources.files("segmentometools") / "data" / "hg19" / "models"


def model_chromosomes(folder=None):
    """Autosomes that have a model in ``folder`` (default: the published models)."""
    folder = published_model_dir() if folder is None else Path(folder)
    return [c for c in AUTOSOMES if (folder / f"{c}.json").is_file()]


def model_from_dict(p) -> HMM:
    e = p["emissions"]
    m, c = e["methylation_fraction"], e["local_cpg_correlation"]
    h, n = e["read_pattern_entropy"], e["cpg_count"]
    return HMM(
        chrom=p["chrom"],
        start_prob=_a(p["start_prob"]), transition=_a(p["transition_matrix"]),
        meth_p0=_a(m["p_zero"]), meth_p1=_a(m["p_one"]),
        meth_alpha=_a(m["alpha"]), meth_beta=_a(m["beta"]),
        corr_p0=_a(c["p_zero"]), corr_p1=_a(c["p_one"]),
        corr_alpha=_a(c["alpha"]), corr_beta=_a(c["beta"]),
        entropy_p0=_a(h["p_zero"]), entropy_shape=_a(h["shape"]),
        entropy_scale=_a(h["scale"]),
        cpg_lambda=_a(n["lambda"]),
    )


def model_to_dict(hmm: HMM) -> dict:
    """Parameters in the JSON layout of the published models (exact floats)."""
    v = lambda x: np.asarray(x, dtype=np.float64).tolist()  # noqa: E731
    return {
        "format_version": 1,
        "chrom": hmm.chrom,
        "genome": "hg19",
        "states": STATES,
        "start_prob": v(hmm.start_prob),
        "transition_matrix": v(hmm.transition),
        "emissions": {
            "methylation_fraction": {
                "distribution": "zero_one_inflated_beta",
                "p_zero": v(hmm.meth_p0), "p_one": v(hmm.meth_p1),
                "alpha": v(hmm.meth_alpha), "beta": v(hmm.meth_beta)},
            "local_cpg_correlation": {
                "distribution": "zero_one_inflated_beta",
                "input_transform": "(x + 1) / 2",
                "p_zero": v(hmm.corr_p0), "p_one": v(hmm.corr_p1),
                "alpha": v(hmm.corr_alpha), "beta": v(hmm.corr_beta)},
            "read_pattern_entropy": {
                "distribution": "zero_inflated_gamma",
                "p_zero": v(hmm.entropy_p0), "shape": v(hmm.entropy_shape),
                "scale": v(hmm.entropy_scale)},
            "cpg_count": {"distribution": "poisson", "lambda": v(hmm.cpg_lambda)},
        },
    }


def save_model(path, hmm: HMM, extra=None):
    p = model_to_dict(hmm)
    p.update(extra or {})
    Path(path).write_text(json.dumps(p, indent=2) + "\n")


def load_models(chroms, folder=None) -> dict:
    """Load the model of each chromosome from ``folder`` (default: published models)."""
    folder = published_model_dir() if folder is None else Path(folder)
    models = {}
    for chrom in chroms:
        path = folder / f"{chrom}.json"
        if not path.is_file():
            raise FileNotFoundError(f"No model for {chrom} in {folder}")
        models[chrom] = model_from_dict(json.loads(path.read_text()))
    return models


# --------------------------------------------------------------------------- #
# Emissions
# --------------------------------------------------------------------------- #
def _inflated_beta(raw, clipped, is0, is1, mid, p0, p1, a, b):
    out = np.empty(len(raw))
    out[is0] = np.log(p0 + _EPS)
    out[is1] = np.log(p1 + _EPS)
    out[mid] = (np.log(max(1.0 - p0 - p1, _EPS))
                + (a - 1) * np.log(clipped[mid])
                + (b - 1) * np.log(1 - clipped[mid])
                - betaln(a, b))
    return out


def emission_terms(hmm: HMM, X):
    """Log-likelihood of each feature, per window (rows) and state (columns).

    Returns four (T, 3) arrays: methylation fraction, local CpG correlation,
    entropy and number of CpGs.
    """
    T = X.shape[0]
    terms = [np.zeros((T, 3)) for _ in range(4)]

    meth_raw = X[:, 0]
    meth = np.clip(meth_raw, _EPS, 1 - _EPS)
    meth_is0, meth_is1 = meth_raw <= _BOUND, meth_raw >= 1 - _BOUND
    meth_mid = ~(meth_is0 | meth_is1)

    # The correlation enters the Beta model as (x + 1) / 2.
    corr_raw = (X[:, 2] + 1) / 2
    corr = np.clip(corr_raw, _EPS, 1 - _EPS)
    corr_is0, corr_is1 = corr_raw <= _BOUND, corr_raw >= 1 - _BOUND
    corr_mid = ~(corr_is0 | corr_is1)

    entropy_raw = X[:, 1]
    entropy = np.maximum(entropy_raw, _EPS)
    entropy_is0 = entropy_raw <= _BOUND
    entropy_pos = ~entropy_is0

    num_cpg = np.maximum(np.rint(X[:, 3]).astype(int), 0)

    for k in range(3):
        terms[0][:, k] = _inflated_beta(meth_raw, meth, meth_is0, meth_is1, meth_mid,
                                        hmm.meth_p0[k], hmm.meth_p1[k],
                                        hmm.meth_alpha[k], hmm.meth_beta[k])
        terms[1][:, k] = _inflated_beta(corr_raw, corr, corr_is0, corr_is1, corr_mid,
                                        hmm.corr_p0[k], hmm.corr_p1[k],
                                        hmm.corr_alpha[k], hmm.corr_beta[k])
        log_entropy = np.empty(T)
        log_entropy[entropy_is0] = np.log(hmm.entropy_p0[k] + _EPS)
        log_entropy[entropy_pos] = (np.log(max(1.0 - hmm.entropy_p0[k], _EPS))
                                    + gamma_dist.logpdf(entropy[entropy_pos],
                                                        a=hmm.entropy_shape[k],
                                                        scale=hmm.entropy_scale[k]))
        terms[2][:, k] = log_entropy
        terms[3][:, k] = poisson.logpmf(num_cpg, mu=hmm.cpg_lambda[k])
    return terms


def log_emissions(hmm: HMM, X):
    """Log emission probability of each window (rows) in each state (columns)."""
    meth, corr, entropy, cpg = emission_terms(hmm, X)
    return meth + corr + entropy + cpg


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
def viterbi(hmm: HMM, logB):
    """Most probable state path (0 unmethylated, 1 transition, 2 methylated)."""
    T = logB.shape[0]
    log_a = np.log(hmm.transition + _TINY)
    delta = np.zeros((T, 3))
    back = np.zeros((T, 3), dtype=int)
    delta[0] = np.log(hmm.start_prob + _TINY) + logB[0]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + log_a        # scores[i, j]: state i -> j
        back[t] = np.argmax(scores, axis=0)
        delta[t] = np.max(scores, axis=0) + logB[t]
    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(delta[-1])
    for t in range(T - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def decode(hmm: HMM, X):
    if X.shape[0] == 0:
        return np.zeros(0, dtype=int)
    return viterbi(hmm, log_emissions(hmm, X))
