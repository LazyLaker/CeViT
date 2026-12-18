# Estimate the correlation matrix by PaEM with a spectral floor for fitted margins or toy Gaussian scores.
import math

import numpy as np
from numpy.linalg import inv
from scipy.stats import norm

from .moments import (
    conditional_moments_batched,
    diagnostics,
    minimum_eigenvalue,
    target_from_x,
)
from .moments import cov2cor as toy_cov2cor

(_GL_NODES, _GL_WEIGHTS) = np.polynomial.legendre.leggauss(64)
_SQRT2 = math.sqrt(2.0)
_TWO_PI = 2.0 * math.pi


def cov2cor(cov):
    d = np.sqrt(np.diag(cov))
    d = np.where(d > 0, d, 1.0)
    return cov / np.outer(d, d)


def bvn_cdf(h, k, rho):
    (h, k, rho) = np.broadcast_arrays(
        np.asarray(h, dtype=float), np.asarray(k, dtype=float), np.asarray(rho, dtype=float)
    )
    rho = np.clip(rho, -0.999, 0.999)
    t = 0.5 * rho[..., None] * (_GL_NODES + 1.0)
    weights = 0.5 * rho[..., None] * _GL_WEIGHTS
    one_m_t2 = 1.0 - t**2
    (hh, kk) = (h[..., None], k[..., None])
    quad = np.exp(-(hh**2 - 2.0 * t * hh * kk + kk**2) / (2.0 * one_m_t2)) / np.sqrt(one_m_t2)
    return norm.cdf(h) * norm.cdf(k) + (quad * weights).sum(-1) / (2.0 * np.pi)


def truncated_bivariate_moments(m, V, c, s, alpha_floor=1e-10, cdf=bvn_cdf):
    n = m.shape[0]
    var = np.maximum(np.diag(V), 1e-12)
    sd = np.sqrt(var)
    rho = V[0, 1] / (sd[0] * sd[1])
    w = (c - m) / sd
    alpha = cdf(-s[:, 0] * w[:, 0], -s[:, 1] * w[:, 1], s[:, 0] * s[:, 1] * rho)
    alpha = np.maximum(alpha, alpha_floor)
    F = np.empty((n, 2))
    H = np.empty((n, 2, 2))
    for k in (0, 1):
        j = 1 - k
        beta = V[j, k] / var[k]
        sd_cond = np.sqrt(max(V[j, j] - V[j, k] * beta, 1e-12))
        m_cond = m[:, j] + beta * (c[:, k] - m[:, k])
        z = (c[:, j] - m_cond) / sd_cond
        prob = norm.cdf(-s[:, j] * z)
        dens_k = norm.pdf(w[:, k]) / sd[k]
        F[:, k] = dens_k * prob
        H[:, j, k] = dens_k * (m_cond * prob + s[:, j] * sd_cond * norm.pdf(z))
        H[:, k, k] = c[:, k] * F[:, k]
    mu = m + s * F / alpha[:, None] @ V
    tail = np.einsum("ik,nk,njk->nij", V, s, H) / alpha[:, None, None]
    M = m[:, :, None] * mu[:, None, :] + V + tail
    M = 0.5 * (M + np.transpose(M, (0, 2, 1)))
    cov = M - mu[:, :, None] * mu[:, None, :]
    (evals, evecs) = np.linalg.eigh(cov)
    cov = np.einsum("nij,nj,nkj->nik", evecs, np.maximum(evals, 0.0), evecs)
    M = cov + mu[:, :, None] * mu[:, None, :]
    return (mu, M)


def paem_gamma(
    u1,
    u2,
    y3,
    y4,
    p3,
    p4,
    eps_floor=0.05,
    max_iter=1000,
    tol=1e-07,
    prob_eps=1e-06,
    damping=0.5,
    trace=None,
    tau_fraction=0.5,
    cdf=bvn_cdf,
):
    U12 = np.column_stack([np.asarray(u1, dtype=float), np.asarray(u2, dtype=float)])
    n = U12.shape[0]
    probs = np.clip(
        np.column_stack([np.asarray(p3, dtype=float), np.asarray(p4, dtype=float)]),
        prob_eps,
        1.0 - prob_eps,
    )
    c = -norm.ppf(probs)
    s = 2.0 * np.column_stack([np.asarray(y3, dtype=float), np.asarray(y4, dtype=float)]) - 1.0
    S12 = U12.T @ U12 / n
    r_n = float(S12[0, 1] / np.sqrt(S12[0, 0] * S12[1, 1]))
    A_n = np.array([[1.0, r_n], [r_n, 1.0]])
    gamma_ref = np.zeros((4, 4))
    gamma_ref[:2, :2] = A_n
    gamma_ref[2:, 2:] = np.eye(2)
    tau_n = 1.0 - abs(r_n)
    if not 0 < tau_fraction < 1 or eps_floor <= 0 or tau_n <= 0:
        raise ValueError("Invalid spectral floor or degenerate residual correlation")
    eps = float(min(eps_floor, tau_fraction * tau_n))
    gamma = gamma_ref.copy()
    delta = np.inf
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        B = gamma[2:, :2] @ inv(gamma[:2, :2])
        V = gamma[2:, 2:] - B @ gamma[:2, 2:]
        (mu, M) = truncated_bivariate_moments(U12 @ B.T, V, c, s, cdf=cdf)
        S = np.empty((4, 4))
        S[:2, :2] = S12
        S[2:, :2] = mu.T @ U12 / n
        S[:2, 2:] = S[2:, :2].T
        S[2:, 2:] = M.mean(axis=0)
        R = cov2cor(0.5 * (S + S.T))
        d_t = float(np.linalg.eigvalsh(R).min())
        kappa = 0.0 if d_t >= eps else (eps - d_t) / (tau_n - eps)
        gamma_new = (R + kappa * gamma_ref) / (1.0 + kappa)
        gamma_new = (1.0 - damping) * gamma + damping * gamma_new
        delta = float(np.linalg.norm(gamma_new - gamma, ord="fro"))
        gamma = gamma_new
        if trace is not None:
            trace.append(
                [n_iter, delta, d_t, kappa, R[2, 3], gamma[2, 3], np.linalg.eigvalsh(gamma)[0]]
            )
        if delta < tol:
            break
    evals = np.linalg.eigvalsh(gamma)
    info = {
        "r_n": r_n,
        "eps": eps,
        "tau_n": tau_n,
        "n_iter": n_iter,
        "delta": delta,
        "kappa": kappa,
        "eigvals": evals,
        "cond": float(evals.max() / max(evals.min(), 1e-12)),
    }
    return (gamma, info)


def fit_paem_batched(dat, epsilon, seed, iterations=200, tol=1e-05):
    rng = np.random.default_rng(seed)
    ref = target_from_x(dat["x"])
    tau = minimum_eigenvalue(ref)
    if not 0 < epsilon < tau:
        raise ValueError("Spectral floor incompatible with continuous correlation")
    g = ref.copy()
    paths = []
    converged = False
    for _ in range(iterations):
        (S, rare, adaptive, mc) = conditional_moments_batched(dat, g, rng)
        R = toy_cov2cor(S)
        d = minimum_eigenvalue(R)
        if d < -1e-07:
            raise FloatingPointError("Invalid conditional second moment")
        weight = max(0.0, (epsilon - d) / (tau - epsilon))
        new = (R + weight * ref) / (1 + weight)
        floor = minimum_eigenvalue(new)
        change = float(np.linalg.norm(new - g))
        if floor < epsilon - 1e-09 or not np.allclose(new[:2, :2], ref[:2, :2], atol=1e-10):
            raise FloatingPointError("PAEM floor or fixed continuous block violated")
        paths.append([floor, change, weight, adaptive, mc, rare])
        g = new
        if change < tol and mc == 0:
            converged = True
            break
    path = np.asarray(paths)
    return dict(
        **diagnostics(g),
        path=path,
        path_min=float(path[:, 0].min()),
        converged=converged,
        completed=True,
        iterations=len(path),
        adaptive_quadrature_count=int(path[:, 3].sum()),
        mc_fallback_count=int(path[:, 4].sum()),
        batched_positive_quadrature_count=int(path[:, 5].sum()),
        epsilon=epsilon,
    )
