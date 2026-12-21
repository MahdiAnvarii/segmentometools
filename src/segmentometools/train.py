"""Training a chromosome HMM by MAP-EM (Section 2.5 of the paper).

This is the training procedure that produced the published models: k-means
initialisation, forward-backward E-step, MAP M-step with fixed priors and bounds,
convergence on the relative log-likelihood improvement, and states sorted by
methylation at the end.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, logsumexp

from .hmm import HMM, emission_terms

N_STATES = 3

# Fixed settings of the procedure
MAX_ITER = 50                 # default, adjustable with --max-iter
SEED = 42                     # default, adjustable with --seed
TOL = 1e-6                    # relative log-likelihood improvement
TRANSITION_PRIOR = 4.0        # Dirichlet alpha = 1 + 4 on the diagonal, 1 elsewhere
BETA_PRIOR = 2.0              # Gamma-like prior on the Beta concentration
GAMMA_PRIOR = 2.0             # Gamma-like prior on Gamma shape and scale
MAX_KAPPA = 300.0             # upper bound of the Beta concentration
SHAPE_BOUNDS = (1.0, 50.0)    # Gamma shape
SCALE_BOUNDS = (1e-6, 50.0)   # Gamma scale
MIN_WINDOWS = 100             # chromosomes with fewer windows are not trained


@dataclass
class TrainingResult:
    hmm: HMM
    n_windows: int
    n_iterations: int
    converged: bool
    final_loglik: float
    loglik_history: list = field(default_factory=list)


class _Params:
    """Parameters in the layout used during training (state x feature arrays)."""

    def __init__(self):
        self.startprob = None
        self.transmat = None
        self.beta_alpha = np.zeros((N_STATES, 2))   # column 0: methylation, 1: correlation
        self.beta_beta = np.zeros((N_STATES, 2))
        self.pi0 = np.full((N_STATES, 2), 0.01)
        self.pi1 = np.full((N_STATES, 2), 0.01)
        self.gamma_shape = np.zeros((N_STATES, 1))
        self.gamma_scale = np.zeros((N_STATES, 1))
        self.entropy_pi0 = np.full(N_STATES, 0.01)
        self.poisson_lambda = np.zeros(N_STATES)

    def to_hmm(self, chrom):
        return HMM(
            chrom=chrom, start_prob=self.startprob, transition=self.transmat,
            meth_p0=self.pi0[:, 0], meth_p1=self.pi1[:, 0],
            meth_alpha=self.beta_alpha[:, 0], meth_beta=self.beta_beta[:, 0],
            corr_p0=self.pi0[:, 1], corr_p1=self.pi1[:, 1],
            corr_alpha=self.beta_alpha[:, 1], corr_beta=self.beta_beta[:, 1],
            entropy_p0=self.entropy_pi0, entropy_shape=self.gamma_shape[:, 0],
            entropy_scale=self.gamma_scale[:, 0], cpg_lambda=self.poisson_lambda,
        )


# --------------------------------------------------------------------------- #
# Initialisation: k-means on transformed features, then moments per cluster
# --------------------------------------------------------------------------- #
def _initialize(X, seed):
    from sklearn.cluster import KMeans

    np.random.seed(seed)
    km = KMeans(n_clusters=N_STATES, random_state=seed, n_init="auto")
    eps = 1e-6
    X_init = X.copy()
    X_init[:, 0] = np.log(np.clip(X[:, 0], eps, 1 - eps) / (1 - np.clip(X[:, 0], eps, 1 - eps)))
    X_init[:, 2] = np.log(np.clip((X[:, 2] + 1) / 2, eps, 1 - eps)
                          / (1 - np.clip((X[:, 2] + 1) / 2, eps, 1 - eps)))
    X_init[:, 1] = np.log(np.maximum(X[:, 1], eps))
    X_init[:, 3] = np.log(np.maximum(X[:, 3], eps))
    labels = km.fit_predict(X_init)

    p = _Params()
    p.startprob = np.bincount(labels, minlength=N_STATES).astype(float)
    p.startprob += 1.0
    p.startprob /= p.startprob.sum()
    p.transmat = np.zeros((N_STATES, N_STATES))
    for i in range(len(labels) - 1):
        p.transmat[labels[i], labels[i + 1]] += 1
    p.transmat += 1.0
    p.transmat /= p.transmat.sum(axis=1, keepdims=True)

    for k in range(N_STATES):
        cluster = X[labels == k]
        if len(cluster) == 0:
            continue
        for col, raw in ((0, cluster[:, 0]), (1, (cluster[:, 2] + 1) / 2)):
            is0, is1 = raw <= eps, raw >= 1 - eps
            interior = raw[~(is0 | is1)]
            n_tot = len(raw)
            p.pi0[k, col] = (is0.sum() + 1.0) / (n_tot + 2.0)
            p.pi1[k, col] = (is1.sum() + 1.0) / (n_tot + 2.0)
            if len(interior) > 1:
                x = np.clip(interior, eps, 1 - eps)
                m = x.mean()
                v = x.var() + eps
                common = max(m * (1 - m) / max(v, eps) - 1, 1.0)
                p.beta_alpha[k, col] = max(m * common, 1e-3)
                p.beta_beta[k, col] = max((1 - m) * common, 1e-3)
            else:
                p.beta_alpha[k, col] = 1.0
                p.beta_beta[k, col] = 1.0

        e_raw = cluster[:, 1]
        e_is0 = e_raw <= eps
        e_interior = e_raw[~e_is0]
        p.entropy_pi0[k] = (e_is0.sum() + 1.0) / (len(e_raw) + 2.0)
        if len(e_interior) > 1:
            m = e_interior.mean()
            v = e_interior.var() + eps
            p.gamma_shape[k, 0] = max(m * m / v, 0.2)
            p.gamma_scale[k, 0] = max(v / m, 1e-6)
        else:
            p.gamma_shape[k, 0] = 1.0
            p.gamma_scale[k, 0] = 1.0

        p.poisson_lambda[k] = max(np.mean(np.maximum(cluster[:, 3], 0)), eps)
    return p


# --------------------------------------------------------------------------- #
# E-step
# --------------------------------------------------------------------------- #
def _e_step(p, X, chrom):
    terms = emission_terms(p.to_hmm(chrom), X)
    logB = terms[0] + terms[1] + terms[2] + terms[3]
    contributions = [[float(np.mean(t[:, k])) for k in range(N_STATES)] for t in terms]

    T = logB.shape[0]
    logA = np.log(p.transmat + 1e-300)
    logPi = np.log(p.startprob + 1e-300)

    log_alpha = np.zeros((T, N_STATES))
    log_alpha[0] = logPi + logB[0]
    for t in range(1, T):
        log_alpha[t] = logB[t] + logsumexp(log_alpha[t - 1][:, None] + logA, axis=0)
    loglik = logsumexp(log_alpha[-1])

    log_beta = np.zeros((T, N_STATES))
    for t in range(T - 2, -1, -1):
        log_beta[t] = logsumexp(logA + logB[t + 1] + log_beta[t + 1], axis=1)

    gamma = np.exp(log_alpha + log_beta - loglik)
    gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)

    xi = np.exp(log_alpha[:-1, :, None] + logA[None, :, :] + logB[1:, None, :]
                + log_beta[1:, None, :] - loglik)
    denom = xi.reshape(T - 1, -1).sum(axis=1)
    positive = denom > 0
    xi[positive] /= denom[positive][:, None, None]
    return gamma, xi, loglik, contributions


# --------------------------------------------------------------------------- #
# M-step
# --------------------------------------------------------------------------- #
def _weighted_beta_fit(x, w):
    eps = 1e-8
    x = np.clip(x, eps, 1 - eps)
    if np.sum(w) <= eps:
        return 1.0, 1.0
    m = np.average(x, weights=w)
    m = np.clip(m, 1e-6, 1 - 1e-6)
    v = np.average((x - m) ** 2, weights=w)
    kappa0 = max(m * (1 - m) / max(v, eps) - 1, 1.0)

    def objective(theta):
        mu = 1 / (1 + np.exp(-theta[0]))
        kappa = 1.0 + np.exp(theta[1])
        a = mu * kappa
        b = (1 - mu) * kappa
        ll = np.sum(w * ((a - 1) * np.log(x) + (b - 1) * np.log(1 - x) - betaln(a, b)))
        prior = (BETA_PRIOR - 1) * np.log(kappa) - BETA_PRIOR * kappa
        return -(ll + prior)

    theta0 = [np.log(m / (1 - m)), np.log(max(kappa0 - 1, eps))]
    bounds = [(None, None), (None, np.log(MAX_KAPPA - 1.0))]
    result = minimize(objective, theta0, method="L-BFGS-B", bounds=bounds)
    mu = 1 / (1 + np.exp(-result.x[0]))
    kappa = 1.0 + np.exp(result.x[1])
    return mu * kappa, (1 - mu) * kappa


def _weighted_gamma_fit(x, w):
    eps = 1e-8
    x = np.maximum(x, eps)

    def objective(theta):
        shape = np.exp(theta[0])
        scale = np.exp(theta[1])
        ll = np.sum(w * ((shape - 1) * np.log(x) - x / scale
                         - shape * np.log(scale) - gammaln(shape)))
        prior = ((GAMMA_PRIOR - 1) * np.log(shape) - GAMMA_PRIOR * shape
                 + (GAMMA_PRIOR - 1) * np.log(scale) - GAMMA_PRIOR * scale)
        return -(ll + prior)

    m = np.average(x, weights=w)
    v = np.average((x - m) ** 2, weights=w)
    shape0 = max(m * m / max(v, eps), 0.5)
    scale0 = max(v / m, eps)
    bounds = [(np.log(SHAPE_BOUNDS[0]), np.log(SHAPE_BOUNDS[1])),
              (np.log(SCALE_BOUNDS[0]), np.log(SCALE_BOUNDS[1]))]
    result = minimize(objective, np.log([shape0, scale0]), method="L-BFGS-B", bounds=bounds)
    return np.exp(result.x)


def _m_step(p, X, gamma, xi):
    eps, bound = 1e-8, 1e-6

    posterior = np.maximum(gamma[0] + np.ones(N_STATES) - 1, 1e-12)
    p.startprob = posterior / posterior.sum()

    alpha_transition = np.ones((N_STATES, N_STATES)) + TRANSITION_PRIOR * np.eye(N_STATES)
    posterior = np.maximum(xi.sum(axis=0) + alpha_transition - 1, 1e-12)
    p.transmat = posterior / posterior.sum(axis=1, keepdims=True)

    columns = ((0, X[:, 0]), (1, (X[:, 2] + 1) / 2))
    masks = []
    for col, raw in columns:
        is0, is1 = raw <= bound, raw >= 1 - bound
        masks.append((col, raw, is0, is1, ~(is0 | is1)))
    for k in range(N_STATES):
        w = gamma[:, k]
        w_sum = max(np.sum(w), eps)
        for col, raw, is0, is1, mid in masks:
            p.pi0[k, col] = (np.sum(w[is0]) + 1.0) / (w_sum + 2.0)
            p.pi1[k, col] = (np.sum(w[is1]) + 1.0) / (w_sum + 2.0)
            a, b = _weighted_beta_fit(np.clip(raw[mid], eps, 1 - eps), w[mid])
            p.beta_alpha[k, col] = a
            p.beta_beta[k, col] = b

    entropy = X[:, 1]
    e_is0 = entropy <= bound
    e_pos = ~e_is0
    for k in range(N_STATES):
        w = gamma[:, k]
        w_sum = max(np.sum(w), eps)
        p.entropy_pi0[k] = (np.sum(w[e_is0]) + 1.0) / (w_sum + 2.0)
        shape, scale = _weighted_gamma_fit(np.maximum(entropy[e_pos], eps), w[e_pos])
        p.gamma_shape[k, 0] = shape
        p.gamma_scale[k, 0] = scale

    num_cpg = np.maximum(np.rint(X[:, 3]).astype(int), 0)
    for k in range(N_STATES):
        w = gamma[:, k]
        w_sum = np.sum(w)
        if w_sum <= eps:
            continue
        p.poisson_lambda[k] = max(np.sum(w * num_cpg) / w_sum, eps)


def _sort_states(p):
    """Order states by expected methylation: unmethylated, transition, methylated."""
    p_mid = np.maximum(1.0 - p.pi0[:, 0] - p.pi1[:, 0], 1e-8)
    beta_mean = p.beta_alpha[:, 0] / (p.beta_alpha[:, 0] + p.beta_beta[:, 0])
    order = np.argsort(p.pi0[:, 0] * 0.0 + p.pi1[:, 0] * 1.0 + p_mid * beta_mean)
    for name in ("beta_alpha", "beta_beta", "pi0", "pi1", "gamma_shape", "gamma_scale",
                 "entropy_pi0", "poisson_lambda", "startprob"):
        setattr(p, name, getattr(p, name)[order])
    p.transmat = p.transmat[order][:, order]


# --------------------------------------------------------------------------- #
# EM loop
# --------------------------------------------------------------------------- #
def _report(log, iteration, loglik, improvement, contributions, p):
    log(f"Iter {iteration:3d} loglik={loglik:.3f} delta={improvement:.6f}")
    log("\nAverage log-likelihood contribution")
    for name, values in zip(("meth", "corr", "entropy", "num_cpg"), contributions):
        log(f"{name:10s} {np.round(values, 2)}")
    for title, values in (("Beta α", p.beta_alpha), ("Beta β", p.beta_beta),
                          ("Gamma shape", p.gamma_shape), ("Gamma scale", p.gamma_scale),
                          ("Poisson lambda", p.poisson_lambda)):
        log(f"\n{title}")
        log(str(np.round(values, 3)))


def train_chromosome(chrom, X, max_iter=MAX_ITER, seed=SEED, log=print):
    """Fit the HMM of one chromosome to its window features X (T x 4).

    ``log`` receives the per-iteration report. Returns a TrainingResult.
    """
    X = np.asarray(X, dtype=np.float64)
    p = _initialize(X, seed)
    history = []
    previous = -np.inf
    converged = False

    gamma, xi, _, _ = _e_step(p, X, chrom)
    for iteration in range(max_iter):
        _m_step(p, X, gamma, xi)
        # The E-step after the M-step gives the log-likelihood of this iteration and
        # the posteriors for the next M-step.
        gamma, xi, loglik, contributions = _e_step(p, X, chrom)
        history.append(float(loglik))
        improvement = loglik - previous
        with np.errstate(invalid="ignore"):          # first iteration: inf / inf
            relative = improvement / max(abs(previous), 1.0)
        _report(log, iteration + 1, loglik, improvement, contributions, p)
        if improvement < -1e-8:
            log("Warning: likelihood decreased.")
        if improvement >= 0 and relative < TOL:
            log("Converged.")
            converged = True
            break
        log("-" * 70)
        previous = loglik

    _sort_states(p)
    return TrainingResult(hmm=p.to_hmm(chrom), n_windows=X.shape[0],
                          n_iterations=len(history), converged=converged,
                          final_loglik=history[-1], loglik_history=history)
