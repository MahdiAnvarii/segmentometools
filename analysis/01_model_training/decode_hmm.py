import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pickle


from collections import Counter
def shannon_entropy(reads_str, counts_str):
    if pd.isna(reads_str) or reads_str == "":
        return np.nan

    reads = reads_str.split(",")
    counts = list(map(int, counts_str.split(",")))
    pattern_counter = Counter()
    for r, c in zip(reads, counts):
        pattern_counter[r] += c
    total = sum(pattern_counter.values())
    if total == 0:
        return np.nan
    probs = np.array(list(pattern_counter.values())) / total
    entropy = -np.sum(probs * np.log2(probs))
    return entropy

def local_cpg_correlation(reads_str, counts_str):
    if pd.isna(reads_str) or reads_str == "":
        return np.nan
    reads = reads_str.split(",")
    counts = list(map(int, counts_str.split(",")))
    total_pairs = 0
    total_agreements = 0
    for read, count in zip(reads, counts):
        if len(read) < 2:
            continue
        agreements = 0
        pairs = len(read) - 1
        for i in range(pairs):
            if read[i] == read[i+1]:
                agreements += 1
        total_agreements += agreements * count
        total_pairs += pairs * count
    if total_pairs == 0:
        return np.nan
    return total_agreements / total_pairs

from scipy.special import logsumexp
from sklearn.cluster import KMeans

class MAPGaussianHMM:
    """
    MAP Gaussian Hidden Markov Model

    Model 2 of thesis.

    Differences from classical Gaussian HMM:

        • Dirichlet prior on transition matrix
        • Gaussian prior on emission means
        • Inverse-Gamma prior on variances

    EM algorithm:
        E-step : Forward-Backward
        M-step : MAP updates
    """

    def __init__(
        self,
        n_states=3,
        covariance_type="full",
        alpha_transition=None,
        mu_prior_mean=0.0,
        kappa0=1.0,
        var_prior_alpha=2.0,
        var_prior_beta=1.0,
        max_iter=100,
        tol=1e-4,
        random_state=42,
    ):

        self.n_states = n_states
        self.covariance_type = covariance_type
        self.mu_prior_mean = mu_prior_mean
        self.kappa0 = kappa0
        self.var_prior_alpha = var_prior_alpha
        self.var_prior_beta = var_prior_beta
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        if alpha_transition is None:
            alpha_transition = np.ones(
                (n_states, n_states)
            )
            alpha_transition += 10 * np.eye(n_states)
        self.alpha_transition = alpha_transition
        self.means_ = None
        self.vars_ = None
        self.transmat_ = None
        self.startprob_ = None
        self.loglik_history = []

    def _initialize(self, X):
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        km = KMeans(
            n_clusters=self.n_states,
            random_state=self.random_state,
            n_init="auto"
        )
        labels = km.fit_predict(X)
        self.means_ = km.cluster_centers_
        self.vars_ = np.zeros(
            (
                self.n_states,
                n_features
            )
        )
        for k in range(self.n_states):
            cluster = X[labels == k]
            if len(cluster) == 0:
                self.vars_[k] = np.ones(n_features)
            else:
                self.vars_[k] = np.var(
                    cluster,
                    axis=0
                ) + 1e-6
        self.startprob_ = np.bincount(
            labels[:1],
            minlength=self.n_states
        ).astype(float)
        self.startprob_ += 1
        self.startprob_ /= self.startprob_.sum()
        counts = np.ones((self.n_states, self.n_states))
        for t in range(len(labels)-1):
            counts[labels[t], labels[t+1]] += 1
        self.transmat_ = counts / counts.sum(axis=1, keepdims=True)

    def _compute_log_likelihood(self, X):
        n_samples = X.shape[0]
        n_features = X.shape[1]
        logB = np.zeros(
            (
                n_samples,
                self.n_states
            )
        )
        for k in range(self.n_states):
            diff = X - self.means_[k]
            term = (
                np.log(
                    2*np.pi*self.vars_[k]
                )
                +
                diff**2 / self.vars_[k]
            )
            logB[:, k] = -0.5 * np.sum(
                term,
                axis=1
            )
        return logB

    def _forward(self, logB):
        T = logB.shape[0]
        log_alpha = np.zeros((T, self.n_states))
        logA = np.log(self.transmat_ + 1e-300)
        logPi = np.log(self.startprob_ + 1e-300)
        # initialization
        log_alpha[0] = logPi + logB[0]
        # recursion
        for t in range(1, T):
            for j in range(self.n_states):
                log_alpha[t, j] = (
                    logB[t, j]
                    +
                    logsumexp(
                        log_alpha[t-1] + logA[:, j]
                    )
                )
        loglik = logsumexp(log_alpha[-1])
        return log_alpha, loglik

    def _backward(self, logB):
        T = logB.shape[0]
        log_beta = np.zeros((T, self.n_states))
        logA = np.log(self.transmat_ + 1e-300)
        log_beta[-1] = 0
        for t in range(T-2, -1, -1):
            for i in range(self.n_states):
                log_beta[t, i] = logsumexp(
                    logA[i]
                    + logB[t+1]
                    + log_beta[t+1]
                )
        return log_beta

    def _compute_gamma(
        self,
        log_alpha,
        log_beta,
        loglik
    ):
        log_gamma = (
            log_alpha
            + log_beta
            - loglik
        )
        gamma = np.exp(log_gamma)
        row_sum = gamma.sum(axis=1, keepdims=True)
        row_sum = np.maximum(row_sum, 1e-300)
        gamma /= row_sum
        return gamma

    def _compute_xi(
        self,
        log_alpha,
        log_beta,
        logB,
        loglik
    ):
        T = logB.shape[0]
        xi = np.zeros(
            (
                T-1,
                self.n_states,
                self.n_states
            )
        )
        logA = np.log(
            self.transmat_
            + 1e-300
        )
        for t in range(T-1):
            temp = (
                log_alpha[t][:, None]
                + logA
                + logB[t+1][None, :]
                + log_beta[t+1][None, :]
                - loglik
            )
            temp = np.exp(temp)
            denom = temp.sum()
            if denom > 0:
                temp /= denom
            xi[t] = temp
        return xi

    def _e_step(self, X):
        logB = self._compute_log_likelihood(X)
        log_alpha, loglik = self._forward(logB)
        log_beta = self._backward(logB)
        gamma = self._compute_gamma(
            log_alpha,
            log_beta,
            loglik
        )
        xi = self._compute_xi(
            log_alpha,
            log_beta,
            logB,
            loglik
        )
        return gamma, xi, loglik

    def _update_transition(self, xi):
        # Expected transition counts
        Nij = xi.sum(axis=0)
        posterior = Nij + self.alpha_transition - 1.0
        posterior += self.kappa0 * np.eye(self.n_states)
        # avoid negative values
        posterior = np.maximum(posterior, 1e-12)
        self.transmat_ = posterior / posterior.sum(
            axis=1,
            keepdims=True
        )

    def _update_startprob(self, gamma):
        alpha0 = np.ones(self.n_states)
        posterior = gamma[0] + alpha0 - 1
        posterior = np.maximum(posterior, 1e-12)
        self.startprob_ = posterior / posterior.sum()

    def _update_means(self, X, gamma):
        Nk = gamma.sum(axis=0)
        for k in range(self.n_states):
            if Nk[k] < 1e-10:
                continue
            xbar = np.average(
                X,
                axis=0,
                weights=gamma[:, k]
            )
            self.means_[k] = (
                self.kappa0 * self.mu_prior_mean
                + Nk[k] * xbar
            ) / (
                self.kappa0 + Nk[k]
            )

    def _update_variances(self, X, gamma):
        Nk = gamma.sum(axis=0)
        for k in range(self.n_states):
            if Nk[k] < 1e-10:
                continue
            xbar = np.average(
                X,
                axis=0,
                weights=gamma[:, k]
            )
            weighted_ss = np.sum(
                gamma[:, k][:, None] *
                (X - xbar) ** 2,
                axis=0
            )
            kappa_n = self.kappa0 + Nk[k]
            alpha_n = self.var_prior_alpha + Nk[k] / 2
            beta_n = (
                self.var_prior_beta
                + 0.5 * weighted_ss
                + (
                    self.kappa0 * Nk[k]
                    / (2 * kappa_n)
                )
                * (xbar - self.mu_prior_mean) ** 2
            )
            self.vars_[k] = beta_n / (alpha_n + 1)
            self.vars_[k] = np.maximum(
                self.vars_[k],
                1e-6
            )

    def _m_step(
        self,
        X,
        gamma,
        xi
    ):
        self._update_startprob(gamma)
        self._update_transition(xi)
        self._update_means(
            X,
            gamma
        )
        self._update_variances(
            X,
            gamma
        )

    def fit(self, X):
        self._training_data = np.asarray(X)
        X = self._training_data
        self._initialize(X)
        previous_loglik = -np.inf
        for iteration in range(self.max_iter):
            gamma, xi, loglik = self._e_step(X)
            self._m_step(
                X,
                gamma,
                xi
            )
            self.loglik_history.append(loglik)
            self.loglik_ = loglik
            improvement = loglik - previous_loglik
            if improvement < -1e-8:
                print("Warning: log-likelihood decreased.")
            print(
                f"Iter {iteration+1:3d} "
                f"loglik={loglik:.3f} "
                f"delta={improvement:.6f}"
            )
            if abs(improvement) < self.tol:
                print("Converged.")
                break
            previous_loglik = loglik
        self.gamma_ = gamma
        self.xi_ = xi
        self.states_ = self.predict()
        return self

    def predict_proba(self, X=None):
        if X is None:
            return self.gamma_
        gamma, _, _ = self._e_step(np.asarray(X))
        return gamma

    def score(self, X):
        _, _, ll = self._e_step(np.asarray(X))
        return ll

    def _viterbi(self, X):
        X = np.asarray(X)
        logB = self._compute_log_likelihood(X)
        T = X.shape[0]
        K = self.n_states
        logA = np.log(self.transmat_ + 1e-300)
        logPi = np.log(self.startprob_ + 1e-300)
        delta = np.zeros((T, K))
        psi = np.zeros((T, K), dtype=int)
        # Initialization
        delta[0] = logPi + logB[0]
        # Recursion
        for t in range(1, T):
            for j in range(K):
                scores = delta[t-1] + logA[:, j]
                psi[t, j] = np.argmax(scores)
                delta[t, j] = np.max(scores) + logB[t, j]
        # Backtracking
        states = np.zeros(T, dtype=int)
        states[-1] = np.argmax(delta[-1])
        for t in range(T-2, -1, -1):
            states[t] = psi[t+1, states[t+1]]
        return states

    def predict(self, X=None):
        if X is None:
            if not hasattr(self, "_training_data"):
                raise ValueError(
                    "No training data stored. "
                    "Call predict(X) or store X during fit()."
                )
            X = self._training_data
        return self._viterbi(X)

import numpy as np
from scipy.special import logsumexp
from scipy.special import betaln
from scipy.stats import gamma as gamma_dist
from scipy.stats import poisson
from sklearn.cluster import KMeans
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.special import digamma
from scipy.special import gammaln


class MAPBetaGaussianHMM(MAPGaussianHMM):
    """
    Bayesian Mixed-Emission Hidden Markov Model.

    Feature model

        methylation_fraction  -> Beta
        entropy               -> Gamma
        local_cpg_corr        -> Beta
        num_cpg               -> Poisson

    Transition matrix

        Dirichlet MAP

    Decoder

        Viterbi
    """

    def __init__(
        self,
        n_states=3,
        alpha_transition=None,
        max_iter=100,
        tol=1e-6,
        random_state=42,
        beta_prior=2.0,
        gamma_prior=2.0,
    ):

        self.n_states = n_states
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        if alpha_transition is None:
            alpha_transition = np.ones(
                (n_states, n_states)
            )
            alpha_transition += 4.0 * np.eye(n_states)
        self.alpha_transition = alpha_transition
        self.startprob_ = None
        self.transmat_ = None
        # Beta parameters
        self.beta_alpha_ = None
        self.beta_beta_ = None
        # Gamma parameters
        # entropy
        self.gamma_shape_ = None
        self.gamma_scale_ = None
        # Poisson parameter
        # num_cpg
        self.poisson_lambda_ = None
        self.loglik_history = []
        self.beta_prior = beta_prior
        self.gamma_prior = gamma_prior

    def _initialize(self, X):
        np.random.seed(self.random_state)
        km = KMeans(
            n_clusters=self.n_states,
            random_state=self.random_state,
            n_init="auto"
        )
        X_init = X.copy()
        eps = 1e-6
        X_init[:,0] = np.log(
            np.clip(X[:,0],eps,1-eps)
            /
            (1-np.clip(X[:,0],eps,1-eps))
        )
        X_init[:,2] = np.log(
            np.clip((X[:,2]+1)/2,eps,1-eps)
            /
            (1-np.clip((X[:,2]+1)/2,eps,1-eps))
        )
        X_init[:,1] = np.log(np.maximum(X[:,1],eps))
        X_init[:,3] = np.log(np.maximum(X[:,3],eps))
        labels = km.fit_predict(X_init)
        self.startprob_ = np.bincount(
            labels,
            minlength=self.n_states
        ).astype(float)
        self.startprob_ += 1.0
        self.startprob_ /= self.startprob_.sum()
        self.transmat_ = np.zeros((self.n_states, self.n_states))
        for i in range(len(labels)-1):
            self.transmat_[labels[i], labels[i+1]] += 1
        self.transmat_ += 1.0  # Dirichlet smoothing
        self.transmat_ /= self.transmat_.sum(axis=1, keepdims=True)
        self.beta_alpha_ = np.zeros((self.n_states,2))
        self.beta_beta_  = np.zeros((self.n_states,2))
        self.pi0_ = np.full((self.n_states,2), 0.01)
        self.pi1_ = np.full((self.n_states,2), 0.01)
        self.gamma_shape_ = np.zeros((self.n_states,1))
        self.gamma_scale_ = np.zeros((self.n_states,1))
        self.entropy_pi0_ = np.full(self.n_states, 0.01)
        self.poisson_lambda_ = np.zeros(self.n_states)
        eps = 1e-6
        for k in range(self.n_states):
            cluster = X[labels==k]
            if len(cluster)==0:
                continue
            #######################################################
            # methylation fraction
            #######################################################
            x_raw = cluster[:,0]
            is0 = x_raw <= eps
            is1 = x_raw >= 1 - eps
            interior = x_raw[~(is0 | is1)]
            n_tot = len(x_raw)
            self.pi0_[k, 0] = (is0.sum() + 1.0) / (n_tot + 2.0)
            self.pi1_[k, 0] = (is1.sum() + 1.0) / (n_tot + 2.0)
            if len(interior) > 1:
                x = np.clip(interior, eps, 1 - eps)
                m = x.mean()
                v = x.var() + eps
                common = max(m * (1 - m) / max(v, eps) - 1, 1.0)
                self.beta_alpha_[k, 0] = max(m * common, 1e-3)
                self.beta_beta_[k, 0] = max((1 - m) * common, 1e-3)
            else:
                self.beta_alpha_[k, 0] = 1.0
                self.beta_beta_[k, 0] = 1.0
            #######################################################
            # local CpG correlation
            #######################################################
            c_raw = (cluster[:,2] + 1) / 2
            is0 = c_raw <= eps
            is1 = c_raw >= 1 - eps
            interior = c_raw[~(is0 | is1)]
            n_tot = len(c_raw)
            self.pi0_[k, 1] = (is0.sum() + 1.0) / (n_tot + 2.0)
            self.pi1_[k, 1] = (is1.sum() + 1.0) / (n_tot + 2.0)
            if len(interior) > 1:
                c = np.clip(interior, eps, 1 - eps)
                m = c.mean()
                v = c.var() + eps
                common = max(m * (1 - m) / max(v, eps) - 1, 1.0)
                self.beta_alpha_[k, 1] = max(m * common, 1e-3)
                self.beta_beta_[k, 1] = max((1 - m) * common, 1e-3)
            else:
                self.beta_alpha_[k, 1] = 1.0
                self.beta_beta_[k, 1] = 1.0
            #######################################################
            # entropy
            #######################################################
            e_raw = cluster[:,1]
            e_is0 = e_raw <= eps
            e_interior = e_raw[~e_is0]
            n_tot = len(e_raw)
            self.entropy_pi0_[k] = (e_is0.sum() + 1.0) / (n_tot + 2.0)
            if len(e_interior) > 1:
                e = e_interior
                m = e.mean()
                v = e.var() + eps
                shape = m*m/v
                scale = v/m
                self.gamma_shape_[k,0] = max(shape,0.2)
                self.gamma_scale_[k,0] = max(scale,1e-6)
            else:
                self.gamma_shape_[k,0] = 1.0
                self.gamma_scale_[k,0] = 1.0
            #######################################################
            # num_cpg
            #######################################################
            cpg = np.maximum(cluster[:,3], 0)
            self.poisson_lambda_[k] = max(
                np.mean(cpg),
                eps
            )

    def _compute_log_likelihood(self,X):
        eps = 1e-8
        T = X.shape[0]
        logB = np.zeros((T,self.n_states))
        meth = np.clip(X[:,0],eps,1-eps)
        corr = np.clip((X[:,2]+1)/2,eps,1-eps)
        entropy = np.maximum(X[:,1],eps)
        num_cpg = np.maximum(
            np.rint(X[:,3]).astype(int),
            0
        )
        eps_bound = 1e-6
        entropy_raw = X[:,1]
        entropy_is0 = entropy_raw <= eps_bound
        entropy_interior = ~entropy_is0
        meth_raw = X[:,0]
        meth_is0 = meth_raw <= eps_bound
        meth_is1 = meth_raw >= 1 - eps_bound
        meth_interior = ~(meth_is0 | meth_is1)
        corr_raw = (X[:,2] + 1) / 2
        corr_is0 = corr_raw <= eps_bound
        corr_is1 = corr_raw >= 1 - eps_bound
        corr_interior = ~(corr_is0 | corr_is1)
        for k in range(self.n_states):
            ##################################################
            # Beta : methylation
            ##################################################
            a = self.beta_alpha_[k,0]
            b = self.beta_beta_[k,0]
            pi0 = self.pi0_[k,0]
            pi1 = self.pi1_[k,0]
            pi_mid = max(1.0 - pi0 - pi1, eps)
            log_meth = np.empty(T)
            log_meth[meth_is0] = np.log(pi0 + eps)
            log_meth[meth_is1] = np.log(pi1 + eps)
            log_meth[meth_interior] = (
                np.log(pi_mid)
                + (a-1)*np.log(meth[meth_interior])
                + (b-1)*np.log(1-meth[meth_interior])
                - betaln(a,b)
            )
            ##################################################
            # Beta : correlation
            ##################################################
            a = self.beta_alpha_[k,1]
            b = self.beta_beta_[k,1]
            pi0 = self.pi0_[k,1]
            pi1 = self.pi1_[k,1]
            pi_mid = max(1.0 - pi0 - pi1, eps)
            log_corr = np.empty(T)
            log_corr[corr_is0] = np.log(pi0 + eps)
            log_corr[corr_is1] = np.log(pi1 + eps)
            log_corr[corr_interior] = (
                np.log(pi_mid)
                + (a-1)*np.log(corr[corr_interior])
                + (b-1)*np.log(1-corr[corr_interior])
                - betaln(a,b)
            )
            ##################################################
            # Gamma : entropy
            ##################################################
            pi0_e = self.entropy_pi0_[k]
            pi_mid_e = max(1.0 - pi0_e, eps)
            log_entropy = np.empty(T)
            log_entropy[entropy_is0] = np.log(pi0_e + eps)
            log_entropy[entropy_interior] = (
                np.log(pi_mid_e)
                + gamma_dist.logpdf(
                    entropy[entropy_interior],
                    a=self.gamma_shape_[k,0],
                    scale=self.gamma_scale_[k,0]
                )
            )
            ##################################################
            # Poisson : num_cpg
            ##################################################
            log_num_cpg = poisson.logpmf(
                num_cpg,
                mu=self.poisson_lambda_[k]
            )
            if k == 0:
                self._feature_contrib = {
                    "meth": [],
                    "corr": [],
                    "entropy": [],
                    "num_cpg": []
                }
            self._feature_contrib["meth"].append(np.mean(log_meth))
            self._feature_contrib["corr"].append(np.mean(log_corr))
            self._feature_contrib["entropy"].append(np.mean(log_entropy))
            self._feature_contrib["num_cpg"].append(np.mean(log_num_cpg))
            logB[:,k] = (
                log_meth
                + log_corr
                + log_entropy
                + log_num_cpg
            )
        return logB

    def _update_transition(self, xi):
        Nij = xi.sum(axis=0)
        posterior = Nij + self.alpha_transition - 1
        #posterior = Nij
        #posterior += self.alpha_transition
        # posterior += 2*np.eye(self.n_states)
        posterior = np.maximum(posterior, 1e-12)
        self.transmat_ = posterior / posterior.sum(
            axis=1,
            keepdims=True
        )

    def _update_startprob(self, gamma):
        alpha0 = np.ones(self.n_states)
        posterior = gamma[0] + alpha0 - 1
        posterior = np.maximum(posterior,1e-12)
        self.startprob_ = posterior / posterior.sum()

    def _weighted_beta_fit(self, x, w):
        eps = 1e-8
        x = np.clip(x, eps, 1 - eps)
        w_sum = np.sum(w)
        if w_sum <= eps:
            return 1.0, 1.0
        m = np.average(x, weights=w)
        m = np.clip(m, 1e-6, 1 - 1e-6)
        v = np.average((x - m) ** 2, weights=w)
        kappa0 = max(
            m * (1 - m) / max(v, eps) - 1,
            1.0
        )
        def objective(theta):
            mu = 1 / (1 + np.exp(-theta[0]))
            kappa = 1.0 + np.exp(theta[1])
            a = mu * kappa
            b = (1 - mu) * kappa
            ll = np.sum(
                w * (
                    (a - 1) * np.log(x)
                    +
                    (b - 1) * np.log(1 - x)
                    -
                    betaln(a, b)
                )
            )
            # Exponential/Gamma-like regularization on concentration
            prior = (
                (self.beta_prior - 1) * np.log(kappa)
                - self.beta_prior * kappa
            )
            return -(ll + prior)
        theta0 = [
            np.log(m / (1 - m)),
            np.log(max(kappa0 - 1, eps))
        ]
        max_kappa = 300.0
        bounds = [
            (None, None),
            (None, np.log(max_kappa - 1.0))
        ]
        result = minimize(
            objective,
            theta0,
            method="L-BFGS-B",
            bounds=bounds
        )
        mu = 1 / (1 + np.exp(-result.x[0]))
        kappa = 1.0 + np.exp(result.x[1])
        a = mu * kappa
        b = (1 - mu) * kappa
        return a, b

    def _weighted_gamma_fit(self, x, w):
        eps = 1e-8
        x = np.maximum(x, eps)
        # w = w / np.sum(w)
        def objective(theta):
            shape = np.exp(theta[0])
            scale = np.exp(theta[1])
            ll = np.sum(
                w * (
                    (shape - 1) * np.log(x)
                    -
                    x / scale
                    -
                    shape * np.log(scale)
                    -
                    gammaln(shape)
                )
            )
            prior = (
                (self.gamma_prior - 1) * np.log(shape)
                - self.gamma_prior * shape
                +
                (self.gamma_prior - 1) * np.log(scale)
                - self.gamma_prior * scale
            )
            return -(ll + prior)
        m = np.average(x, weights=w)
        v = np.average((x - m) ** 2, weights=w)
        shape0 = max(m * m / max(v, eps), 0.5)
        scale0 = max(v / m, eps)
        min_shape, max_shape = 1.0, 50.0
        min_scale, max_scale = 1e-6, 50.0
        bounds = [
            (np.log(min_shape), np.log(max_shape)),
            (np.log(min_scale), np.log(max_scale))
        ]
        result = minimize(
            objective,
            np.log([shape0, scale0]),
            method="L-BFGS-B",
            bounds=bounds
        )
        return np.exp(result.x)

    def _update_beta(self, X, gamma):
        eps = 1e-8
        eps_bound = 1e-6
        meth_raw = X[:,0]
        meth_is0 = meth_raw <= eps_bound
        meth_is1 = meth_raw >= 1 - eps_bound
        meth_interior = ~(meth_is0 | meth_is1)
        corr_raw = (X[:,2] + 1) / 2
        corr_is0 = corr_raw <= eps_bound
        corr_is1 = corr_raw >= 1 - eps_bound
        corr_interior = ~(corr_is0 | corr_is1)
        for k in range(self.n_states):
            w = gamma[:, k]
            w_sum = max(np.sum(w), eps)
            # methylation fraction
            w0 = np.sum(w[meth_is0])
            w1 = np.sum(w[meth_is1])
            self.pi0_[k, 0] = (w0 + 1.0) / (w_sum + 2.0)
            self.pi1_[k, 0] = (w1 + 1.0) / (w_sum + 2.0)
            a, b = self._weighted_beta_fit(
                np.clip(meth_raw[meth_interior], eps, 1 - eps),
                w[meth_interior]
            )
            self.beta_alpha_[k, 0] = a
            self.beta_beta_[k, 0] = b
            # local CpG correlation
            w0 = np.sum(w[corr_is0])
            w1 = np.sum(w[corr_is1])
            self.pi0_[k, 1] = (w0 + 1.0) / (w_sum + 2.0)
            self.pi1_[k, 1] = (w1 + 1.0) / (w_sum + 2.0)
            a, b = self._weighted_beta_fit(
                np.clip(corr_raw[corr_interior], eps, 1 - eps),
                w[corr_interior]
            )
            self.beta_alpha_[k, 1] = a
            self.beta_beta_[k, 1] = b

    def _update_gamma(self, X, gamma):
        eps = 1e-8
        eps_bound = 1e-6
        entropy_raw = X[:,1]
        entropy_is0 = entropy_raw <= eps_bound
        entropy_interior = ~entropy_is0
        for k in range(self.n_states):
            w = gamma[:, k]
            w_sum = max(np.sum(w), eps)
            ####################################
            # entropy -> zero-inflated Gamma
            ####################################
            w0 = np.sum(w[entropy_is0])
            self.entropy_pi0_[k] = (w0 + 1.0) / (w_sum + 2.0)
            shape, scale = self._weighted_gamma_fit(
                np.maximum(entropy_raw[entropy_interior], eps),
                w[entropy_interior]
            )
            self.gamma_shape_[k,0] = shape
            self.gamma_scale_[k,0] = scale

    def _update_poisson(self, X, gamma):
        eps = 1e-8
        num_cpg = np.maximum(
            np.rint(X[:,3]).astype(int),
            0
        )
        for k in range(self.n_states):
            w = gamma[:, k]
            w_sum = np.sum(w)
            if w_sum <= eps:
                continue
            self.poisson_lambda_[k] = max(
                np.sum(w * num_cpg) / w_sum,
                eps
            )

    def _sort_states_by_methylation(self, gamma, xi):
        pi1 = self.pi1_[:, 0]
        pi0 = self.pi0_[:, 0]
        pi_mid = np.maximum(1.0 - pi0 - pi1, 1e-8)
        beta_mean = self.beta_alpha_[:,0] / (
            self.beta_alpha_[:,0] + self.beta_beta_[:,0]
        )
        mean_meth = pi0 * 0.0 + pi1 * 1.0 + pi_mid * beta_mean
        order = np.argsort(mean_meth)
        self.beta_alpha_ = self.beta_alpha_[order]
        self.beta_beta_ = self.beta_beta_[order]
        self.pi0_ = self.pi0_[order]
        self.pi1_ = self.pi1_[order]
        self.gamma_shape_ = self.gamma_shape_[order]
        self.gamma_scale_ = self.gamma_scale_[order]
        self.entropy_pi0_ = self.entropy_pi0_[order]
        self.poisson_lambda_ = self.poisson_lambda_[order]
        self.startprob_ = self.startprob_[order]
        self.transmat_ = self.transmat_[order][:, order]
        gamma = gamma[:, order]
        if xi.ndim == 3:
            xi = xi[:, order][:, :, order]
        else:
            xi = xi[order][:, order]
        return gamma, xi

    def _m_step(
        self,
        X,
        gamma,
        xi
    ):
        self._update_startprob(gamma)
        self._update_transition(xi)
        self._update_beta(
            X,
            gamma
        )
        self._update_gamma(
            X,
            gamma
        )
        self._update_poisson(
            X,
            gamma
        )

    def _e_step(self, X):
        logB = self._compute_log_likelihood(X)
        log_alpha, loglik = self._forward(logB)
        log_beta = self._backward(logB)
        gamma = self._compute_gamma(
            log_alpha,
            log_beta,
            loglik
        )
        xi = self._compute_xi(
            log_alpha,
            log_beta,
            logB,
            loglik
        )
        return gamma, xi, loglik

    def fit(self, X):
        self._training_data = np.asarray(X)
        X = self._training_data
        self._initialize(X)
        previous_loglik = -np.inf
        for iteration in range(self.max_iter):
            gamma, xi, _ = self._e_step(X)
            self._m_step(X, gamma, xi)
            gamma, xi, loglik = self._e_step(X)
            self.loglik_history.append(loglik)
            improvement = loglik - previous_loglik
            relative_improvement = (
                improvement /
                max(abs(previous_loglik), 1.0)
            )
            print(
                f"Iter {iteration+1:3d} "
                f"loglik={loglik:.3f} "
                f"delta={improvement:.6f}"
            )
            print("\nAverage log-likelihood contribution")
            for name in self._feature_contrib:
                print(
                    f"{name:10s}",
                    np.round(self._feature_contrib[name],2)
                )
            print("\nBeta α")
            print(np.round(self.beta_alpha_,3))
            print("\nBeta β")
            print(np.round(self.beta_beta_,3))
            print("\nGamma shape")
            print(np.round(self.gamma_shape_,3))
            print("\nGamma scale")
            print(np.round(self.gamma_scale_,3))
            print("\nPoisson lambda")
            print(np.round(self.poisson_lambda_,3))
            if improvement < -1e-8:
                print("Warning: likelihood decreased.")
            if (improvement >= 0 and relative_improvement < self.tol):
                print("Converged.")
                break
            print("-"*70)
            previous_loglik = loglik
        gamma, xi = self._sort_states_by_methylation(gamma, xi)
        self.gamma_ = gamma
        self.xi_ = xi
        # Posterior uncertainty of each window
        self.posterior_entropy = -np.sum(
            self.gamma_
            * np.log(self.gamma_ + 1e-12),
            axis=1
        )
        self.loglik_ = loglik
        self.states_ = self.predict()
        return self

    def predict_proba(self, X=None):
        if X is None:
            return self.gamma_
        gamma, _, _ = self._e_step(np.asarray(X))
        return gamma

    def score(self, X):
        _, _, loglik = self._e_step(np.asarray(X))
        return loglik

    def predict(self, X=None):
        if X is None:
            X = self._training_data
        return self._viterbi(X)

    def emission_parameters(self):
        return {
            "beta_alpha": self.beta_alpha_,
            "beta_beta": self.beta_beta_,
            "pi0": self.pi0_,
            "pi1": self.pi1_,
            "gamma_shape": self.gamma_shape_,
            "gamma_scale": self.gamma_scale_,
            "entropy_pi0": self.entropy_pi0_,
            "poisson_lambda": self.poisson_lambda_,
            "transition": self.transmat_
        }

if len(sys.argv) != 2:
    print(f"Usage: {sys.argv[0]} <CSVFILE>")
    sys.exit(1)

CSVFILE = Path(sys.argv[1])


BASE = CSVFILE.with_suffix("")
PATFILE = BASE.with_suffix(".pat")
BETAFILE = BASE.with_suffix(".beta")
WGBSFILE = Path(str(BASE) + "_wgbstools.bed")
BEDFILE = BASE.with_suffix(".bed")
DATAFILE = "Data_" + str(BASE) + ".csv"
SEGMENTFILE = "Segments_" + str(BASE) + ".bed"


CHROMS = ["chr" + str(i) for i in range(1, 23)]
callable_wgbs = pd.read_csv("callable_wgbs.bed", sep="\t", header=None, names=["chrom", "start", "end"])

for chr in CHROMS:
    print(f"Loading Files {chr}...")
    if not (Path(chr) / CSVFILE).exists():
        print(f"Error: file not found: {chr}/{CSVFILE}")
        sys.exit(1)
    z42n = pd.read_csv(f"{chr}/{WGBSFILE}", delimiter="\t", header=None,
                    names=["chrom","start_pos","end_pos","methylated","coverage"])
    z42n2 = pd.read_csv(f"{chr}/{BEDFILE}", delimiter="\t")
    z42n["cpg_index"] = z42n2["cpg_index"]

    START_POSITIN = int(callable_wgbs.loc[callable_wgbs["chrom"] == z42n["chrom"].iloc[0], "start"].iloc[0])

    z42n["window"] = (z42n["start_pos"]-START_POSITIN)//50+1
    z42n = z42n[z42n["window"]>0]

    windows = (
        z42n.groupby(["chrom", "window"], as_index=False)
        .agg(
            methylated=("methylated", "sum"),
            coverage=("coverage", "sum"),
            cpg_start=("cpg_index", "min"),
            cpg_end=("cpg_index", "max")
        )
    )
    windows["window_start"] = START_POSITIN + (windows["window"]-1)*50 # window 50
    windows["window_end"] = START_POSITIN + (windows["window"]-1)*50 + 49
    windows = windows[windows["cpg_start"] != windows["cpg_end"]]
    windows.reset_index(inplace=True, drop=True)


    print("Extracting Features...")
    windows["methylation_fraction"] = windows["methylated"] / windows["coverage"]
    windows["num_cpg"] = (windows["cpg_end"] - windows["cpg_start"] + 1)

    pat_file = pd.read_csv(f"{chr}/{CSVFILE}", delimiter=",")
    pat_file["cpg_end"] = pat_file["cpg_index"] + pat_file["methylation_pattern"].apply(len)

    reads_dict = {i: [] for i in windows.index}
    counts_dict = {i: [] for i in windows.index}

    window_starts = windows["cpg_start"].values
    window_ends = windows["cpg_end"].values

    for _, row in pat_file.iterrows():
        read_start = row["cpg_index"]
        pattern = row["methylation_pattern"]
        count = row["count"]
        read_len = len(pattern)
        read_end = read_start + read_len - 1
        start_idx = np.searchsorted(
            window_ends,
            read_start,
            side="left"
        )
        idx = start_idx
        while idx < len(windows):
            w_start = window_starts[idx]
            w_end   = window_ends[idx]
            # no more overlap possible
            if w_start > read_end:
                break
            # overlap region
            overlap_start = max(read_start, w_start)
            overlap_end   = min(read_end, w_end)
            # overlap exists
            if overlap_start <= overlap_end:
                # pattern indices
                pattern_start_idx = overlap_start - read_start
                pattern_end_idx   = overlap_end - read_start + 1
                subpattern = pattern[
                    pattern_start_idx : pattern_end_idx
                ]
                if len(subpattern) > 0:
                    reads_dict[idx].append(subpattern)
                    counts_dict[idx].append(str(count))
            idx += 1

    # attach results
    windows["reads"] = [
        ",".join(reads_dict[i]) for i in windows.index
    ]
    windows["counts"] = [
        ",".join(counts_dict[i]) for i in windows.index
    ]

    windows = windows[windows["counts"] != '']
    windows.reset_index(inplace=True, drop=True)
    windows["total_reads"] = windows["counts"].apply(lambda x: sum(map(int, x.split(","))))
    windows["unique_reads"] = windows["reads"].apply(lambda x: len(set(x.split(","))))
    windows["mean_read_length"] = windows.apply(
        lambda row: np.average(
            [len(r) for r in row["reads"].split(",")],
            weights=[int(c) for c in row["counts"].split(",")]
        ),
        axis=1
    )
    windows["log_total_reads"] = np.log2(windows["total_reads"]+1)



    windows["entropy"] = windows.apply(
        lambda x: shannon_entropy(
            x["reads"],
            x["counts"]
        ),
        axis=1
    )



    windows["local_cpg_corr"] = windows.apply(
        lambda x: local_cpg_correlation(
            x["reads"],
            x["counts"]
        ),
        axis=1
    )
    windows = windows[~windows["local_cpg_corr"].isnull()]
    windows.reset_index(inplace=True, drop=True)

    features = [
        "methylation_fraction",
        "entropy",
        "local_cpg_corr",
        "num_cpg"]


    print("Modeling...")
    N_STATES = 3
    X = windows[features].values




    with open(f"{chr}/Model_3.pkl", "rb") as f:
        model3 = pickle.load(f)

    gamma = model3.predict_proba(X)
    windows["p_state0"] = gamma[:,0]
    windows["p_state1"] = gamma[:,1]
    windows["p_state2"] = gamma[:,2]
    print(np.round(model3.transmat_, 4))

    states = model3.predict(X)
    windows["state"] = states
    print(windows["state"].value_counts())

    state_summary = windows.groupby("state")[features].mean()
    print(state_summary)

    hidden_states = {
        0: "hypomethylated stable",
        2: "hypermethylated stable",
        1: "transition boundary"
    }
    windows["biological_state"] = windows["state"].apply(lambda x: hidden_states[x])

    transition_matrix = pd.DataFrame( model3.transmat_, columns=[f"to_state_{i}" for i in range(N_STATES)], index=[f"from_state_{i}" for i in range(N_STATES)] ) 
    print("\nTransition Matrix:\n") 
    print(transition_matrix)


    print("Segmentation...")
    MAX_GAP = 1000  # bp
    segments = []
    segment_start_bp = windows.iloc[0]["window_start"]
    segment_end_bp = windows.iloc[0]["window_end"]
    segment_state = windows.iloc[0]["state"]
    segment_chrom = windows.iloc[0]["chrom"]
    segment_windows = 1
    for i in range(1, len(windows)):
        prev = windows.iloc[i - 1]
        curr = windows.iloc[i]
        gap = curr["window_start"] - prev["window_end"] - 1
        if (
            curr["state"] == segment_state
            and gap <= MAX_GAP
        ):
            segment_end_bp = curr["window_end"]
            segment_windows += 1
        else:
            segments.append({
                "chrom": segment_chrom,
                "start": segment_start_bp,
                "end": segment_end_bp,
                "state": windows.iloc[i - 1]["biological_state"],
                "num_windows": segment_windows,
                "length": segment_end_bp - segment_start_bp + 1
            })
            segment_chrom = curr["chrom"]
            segment_state = curr["state"]
            segment_start_bp = curr["window_start"]
            segment_end_bp = curr["window_end"]
            segment_windows = 1
    segments.append({
        "chrom": segment_chrom,
        "start": segment_start_bp,
        "end": segment_end_bp,
        "state": windows.iloc[-1]["biological_state"],
        "num_windows": segment_windows,
        "length": segment_end_bp - segment_start_bp + 1
    })
    segments_df = pd.DataFrame(segments)

    print(segments_df["length"].describe())
    print(segments_df.groupby("state")["length"].describe())


    print("Saving")
    segments_df[["chrom", "start", "end", "state"]].to_csv(
        f"{chr}/{SEGMENTFILE}",
        sep="\t",
        header=False,
        index=False
    )
    windows.to_csv(f"{chr}/{DATAFILE}", index=False)
