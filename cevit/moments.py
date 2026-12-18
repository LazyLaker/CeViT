# Compute conditional moments of the two truncated Gaussian coordinates.
import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad_vec
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr, ndtr, ndtri_exp

PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
NODES = {n: leggauss(n) for n in (24, 48, 96)}
LOG2PI = math.log(2 * math.pi)


def validated_data(residuals, gaussian_scores, labels):
    data = dict(
        x=np.asarray(residuals, dtype=float),
        h=np.asarray(gaussian_scores, dtype=float),
        y=np.asarray(labels, dtype=float),
    )
    x = data["x"]
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 2:
        raise ValueError("residuals must have shape (n, 2), with n >= 2")
    if any((a.shape != x.shape for a in data.values())):
        raise ValueError("All three inputs must have the same shape (n, 2)")
    if any((not np.isfinite(a).all() for a in data.values())):
        raise ValueError("All inputs must be finite")
    if not np.isin(data["y"], (0, 1)).all():
        raise ValueError("labels must contain only 0 and 1")
    if np.any(np.mean(x**2, axis=0) <= 0):
        raise ValueError("Each regression residual must have positive second moment")
    try:
        np.linalg.cholesky(x.T @ x / len(x))
    except np.linalg.LinAlgError as error:
        raise ValueError("The fixed regression second-moment block is singular") from error
    data["y"] = data["y"].astype(int)
    return data


def minimum_eigenvalue(g):
    return float(np.linalg.eigvalsh(g)[0])


def cov2cor(s):
    d = np.diag(s)
    if not np.isfinite(s).all() or np.any(d <= 0):
        raise FloatingPointError("Invalid complete second moment")
    g = s / np.sqrt(np.outer(d, d))
    return (g + g.T) / 2


def bvn_cdf(h, k, rho, order=48):
    (h, k, rho) = np.broadcast_arrays(h, k, rho)
    if np.any(np.abs(rho) >= 1):
        raise ValueError("Non-interior bivariate correlation")
    (nodes, weights) = NODES[order]
    angle = np.arcsin(rho)[..., None]
    theta = 0.5 * angle * (nodes + 1)
    (sin, cos) = (np.sin(theta), np.cos(theta))
    (hh, kk) = (h[..., None], k[..., None])
    exponent = -(hh * hh - 2 * sin * hh * kk + kk * kk) / (2 * cos * cos)
    return ndtr(h) * ndtr(k) + np.sum(np.exp(exponent) * weights, axis=-1) * (
        0.5 * angle[..., 0]
    ) / (2 * np.pi)


def sample_one_sided(mean, sd, bound, sign, rng):
    r = rng.random(np.shape(mean))
    log_r = np.log(np.maximum(r, np.nextafter(0.0, 1.0)))
    a = (bound - mean) / sd
    z = np.empty_like(mean)
    lower = sign > 0
    z[lower] = -ndtri_exp(log_ndtr(-a[lower]) + log_r[lower])
    z[~lower] = ndtri_exp(log_ndtr(a[~lower]) + log_r[~lower])
    value = mean + sd * z
    if not np.isfinite(value).all() or np.any(sign * (value - bound) < -1e-09):
        raise FloatingPointError("Truncated-normal support or finiteness failure")
    return value


def latent_start(dat):
    return np.where(dat["y"] == 1, np.maximum(-dat["h"], 0) + 0.5, np.minimum(-dat["h"], 0) - 0.5)


def latent_sweeps(z, g, dat, rng, sweeps=3):
    precision = np.linalg.solve(g, np.eye(4))
    sign = 2 * dat["y"] - 1
    for _ in range(sweeps):
        for j in range(2):
            k = j + 2
            mu = (
                -(dat["x"] @ precision[:2, k] + z[:, 1 - j] * precision[3 - j, k]) / precision[k, k]
            )
            sd = np.sqrt(1 / precision[k, k])
            z[:, j] = sample_one_sided(mu, sd, -dat["h"][:, j], sign[:, j], rng)
    return z


def target_from_x(x):
    g = np.eye(4)
    g[:2, :2] = cov2cor(x.T @ x / len(x))
    return g


def diagnostics(g):
    ev = np.linalg.eigvalsh(g)
    schur = g[2:, 2:] - g[2:, :2] @ np.linalg.solve(g[:2, :2], g[:2, 2:])
    return dict(
        lambda_min=float(ev[0]),
        condition=float(ev[-1] / ev[0]),
        schur_lambda_min=minimum_eigenvalue(schur),
        matrix=g,
        correlations={f"gamma{i + 1}{j + 1}": float(g[i, j]) for (i, j) in PAIRS},
    )


def positive_quadrature(mu, V, h, y):
    sign = 2 * y - 1
    m = sign * mu
    v = V * np.outer(sign, sign)
    lower = -sign * h
    sd = np.sqrt(v[0, 0])
    beta = v[1, 0] / sd
    tau = np.sqrt(v[1, 1] - v[1, 0] ** 2 / v[0, 0])
    a = (lower[0] - m[0]) / sd

    def log_weight(z):
        conditional = m[1] + beta * z
        t = (lower[1] - conditional) / tau
        return -0.5 * z * z - 0.5 * LOG2PI + log_ndtr(-t)

    upper = max(a, abs((lower[1] - m[1]) / np.sqrt(v[1, 1])), 0.0) + 12
    optimum = minimize_scalar(
        lambda z: -log_weight(z), bounds=(a, upper), method="bounded", options={"xatol": 1e-09}
    )
    mode = a if log_weight(a) >= log_weight(optimum.x) else float(optimum.x)
    log_scale = log_weight(mode)
    dilation = max(1.0, abs(mode), abs(a))

    def integrand(t):
        z = mode + t / dilation
        x1 = m[0] + sd * z
        conditional = m[1] + beta * z
        cutoff = (lower[1] - conditional) / tau
        log_tail = log_ndtr(-cutoff)
        log_weight_scaled = -0.5 * z * z - 0.5 * LOG2PI + log_tail - log_scale
        if log_weight_scaled < -740:
            return np.zeros(6)
        mills = np.exp(-0.5 * cutoff * cutoff - 0.5 * LOG2PI - log_tail)
        x2 = conditional + tau * mills
        variance = tau * tau * (1 + cutoff * mills - mills * mills)
        if variance < -1e-07:
            raise ArithmeticError("Unresolved tail conditional variance")
        second2 = x2 * x2 + variance
        weight = np.exp(log_weight_scaled)
        return weight * np.array([1.0, x1, x2, x1 * x1, x1 * x2, second2])

    left = (a - mode) * dilation
    (J1, err1) = quad_vec(integrand, left, 0.0, epsabs=1e-10, epsrel=1e-08)
    (J2, err2) = quad_vec(integrand, 0.0, np.inf, epsabs=1e-10, epsrel=1e-08)
    J = J1 + J2
    if not np.isfinite(J).all() or J[0] <= 0 or (err1 + err2) / J[0] > 2e-05:
        raise ArithmeticError("Adaptive moment quadrature unresolved")
    mean = sign * J[1:3] / J[0]
    second = np.array([[J[3], J[4]], [J[4], J[5]]]) / J[0] * np.outer(sign, sign)
    if minimum_eigenvalue(second - np.outer(mean, mean)) < -1e-07:
        raise ArithmeticError("Adaptive moments fail covariance check")
    return (mean, second)


def mc_moment(mu, V, h, y, rng, burn=300, retained=600):
    sign = 2 * y - 1
    z = np.where(y == 1, np.maximum(-h, mu) + 0.1, np.minimum(-h, mu) - 0.1)
    precision = np.linalg.inv(V)
    (first, second) = (np.zeros(2), np.zeros((2, 2)))
    for t in range(burn + retained):
        for j in range(2):
            k = 1 - j
            mean = mu[j] - precision[j, k] / precision[j, j] * (z[k] - mu[k])
            z[j] = sample_one_sided(
                np.array([mean]),
                np.sqrt(1 / precision[j, j]),
                np.array([-h[j]]),
                np.array([sign[j]]),
                rng,
            )[0]
        if t >= burn:
            first += z
            second += np.outer(z, z)
    return (first / retained, second / retained)


QUADRATURE_NODES = {n: leggauss(n) for n in (64, 128, 256)}


def positive_batch(mu, V, h, y):
    sign = 2 * y - 1
    m = sign * mu
    lower = -sign * h
    sd = np.sqrt(V[0, 0])
    tau = np.sqrt(V[1, 1] - V[1, 0] ** 2 / V[0, 0])
    beta = sign[:, 0] * sign[:, 1] * V[1, 0] / sd
    a = (lower[:, 0] - m[:, 0]) / sd
    b = beta / tau

    def logw(z):
        t = (lower[:, 1] - m[:, 1] - beta * z) / tau
        return -0.5 * z * z - 0.5 * np.log(2 * np.pi) + log_ndtr(-t)

    def derivative(z):
        t = (lower[:, 1] - m[:, 1] - beta * z) / tau
        mills = np.exp(-0.5 * t * t - 0.5 * np.log(2 * np.pi) - log_ndtr(-t))
        return -z + b * mills

    lo = a.copy()
    hi = (
        np.maximum.reduce([a, np.abs((lower[:, 1] - m[:, 1]) / np.sqrt(V[1, 1])), np.zeros(len(a))])
        + 12
    )
    boundary = derivative(a) <= 0
    for _ in range(48):
        middle = (lo + hi) / 2
        right = derivative(middle) > 0
        lo = np.where(right, middle, lo)
        hi = np.where(right, hi, middle)
    mode = np.where(boundary, a, (lo + hi) / 2)
    scale = logw(mode)
    left = np.maximum(a, mode - 12)
    right = mode + 12

    def integrate(order):
        (nodes, weights) = QUADRATURE_NODES[order]
        z = left[:, None] + (right - left)[:, None] * (nodes + 1) / 2
        t = (lower[:, 1, None] - m[:, 1, None] - beta[:, None] * z) / tau
        logs = -0.5 * z * z - 0.5 * np.log(2 * np.pi) + log_ndtr(-t) - scale[:, None]
        weighted = np.exp(logs) * weights
        norm = weighted.sum(1)
        weighted = weighted / norm[:, None]
        mills = np.exp(-0.5 * t * t - 0.5 * np.log(2 * np.pi) - log_ndtr(-t))
        first0 = m[:, 0, None] + sd * z
        cond = m[:, 1, None] + beta[:, None] * z
        first1 = np.where(t > 0, lower[:, 1, None] + tau * (mills - t), cond + tau * mills)
        var1 = tau * tau * (1 + t * mills - mills * mills)
        values = np.stack(
            [first0, first1, first0 * first0, first0 * first1, first1 * first1 + var1], axis=2
        )
        values = np.sum(weighted[:, :, None] * values, axis=1)
        return values

    low = integrate(64)
    high = integrate(128)
    error = np.max(np.abs(high - low) / (1 + np.abs(high)), axis=1)
    bad = ~np.isfinite(high).all(1) | (error > 2e-09) | (derivative(hi) > 1e-08)
    if np.any(bad):
        fine = integrate(256)
        fine_error = np.max(np.abs(fine - high) / (1 + np.abs(fine)), axis=1)
        high[bad] = fine[bad]
        bad = ~np.isfinite(high).all(1) | (fine_error > 2e-09) | (derivative(hi) > 1e-08)
    mean = high[:, :2] * sign
    second = np.empty((len(mu), 2, 2))
    second[:, 0, 0] = high[:, 2]
    second[:, 1, 1] = high[:, 4]
    second[:, 0, 1] = second[:, 1, 0] = high[:, 3] * sign[:, 0] * sign[:, 1]
    covariance = second - mean[:, :, None] * mean[:, None, :]
    finite = np.isfinite(covariance).all((1, 2))
    bad |= ~finite
    bad[finite] |= np.linalg.eigvalsh(covariance[finite])[:, 0] < -1e-07
    return (mean, second, bad)


def conditional_moments_batched(dat, g, rng):
    ab = np.linalg.solve(g[:2, :2], g[:2, 2:])
    mu = dat["x"] @ ab
    V = g[2:, 2:] - g[2:, :2] @ ab
    V = (V + V.T) / 2
    np.linalg.cholesky(V)
    sign = 2 * dat["y"] - 1
    sd = np.sqrt(np.diag(V))
    a = sign / sd
    t = a * (mu + dat["h"])
    rho = sign[:, 0] * sign[:, 1] * V[0, 1] / np.prod(sd)
    p = bvn_cdf(t[:, 0], t[:, 1], rho, 48)
    p2 = bvn_cdf(t[:, 0], t[:, 1], rho, 24)
    bad = ~np.isfinite(p) | (p < 1e-08) | (np.abs(p - p2) > 1e-07 * np.maximum(p, 1e-300))
    safe = np.where(bad, 1.0, p)
    root = np.sqrt(1 - rho * rho)
    phi = np.exp(-t * t / 2) / np.sqrt(2 * np.pi)
    grad = phi * ndtr(
        np.column_stack([(t[:, 1] - rho * t[:, 0]) / root, (t[:, 0] - rho * t[:, 1]) / root])
    )
    density = np.exp(
        -(t[:, 0] ** 2 - 2 * rho * t[:, 0] * t[:, 1] + t[:, 1] ** 2) / (2 * root**2)
    ) / (2 * np.pi * root)
    H = np.empty((len(mu), 2, 2))
    H[:, 0, 0] = -t[:, 0] * grad[:, 0] - rho * density
    H[:, 1, 1] = -t[:, 1] * grad[:, 1] - rho * density
    H[:, 0, 1] = H[:, 1, 0] = density
    gm = a * grad / safe[:, None]
    HM = H * a[:, :, None] * a[:, None, :] / safe[:, None, None]
    mean = mu + gm @ V
    W = V + np.einsum("ij,njk,kl->nil", V, HM - gm[:, :, None] * gm[:, None, :], V)
    W = (W + W.transpose(0, 2, 1)) / 2
    finite = np.isfinite(mean).all(1) & np.isfinite(W).all((1, 2))
    bad |= ~finite
    bad[finite] |= np.linalg.eigvalsh(W[finite])[:, 0] < -1e-07
    second = W + mean[:, :, None] * mean[:, None, :]
    rare = int(bad.sum())
    adaptive = monte_carlo = 0
    if rare:
        indices = np.flatnonzero(bad)
        (first, raw, unresolved) = positive_batch(
            mu[indices], V, dat["h"][indices], dat["y"][indices]
        )
        mean[indices] = first
        second[indices] = raw
        for i in indices[unresolved]:
            adaptive += 1
            try:
                (mean[i], second[i]) = positive_quadrature(mu[i], V, dat["h"][i], dat["y"][i])
            except ArithmeticError:
                (mean[i], second[i]) = mc_moment(mu[i], V, dat["h"][i], dat["y"][i], rng)
                monte_carlo += 1
    x = dat["x"]
    S = np.empty((4, 4))
    S[:2, :2] = x.T @ x / len(x)
    S[:2, 2:] = x.T @ mean / len(x)
    S[2:, :2] = S[:2, 2:].T
    S[2:, 2:] = second.mean(0)
    return ((S + S.T) / 2, rare, adaptive, monte_carlo)
