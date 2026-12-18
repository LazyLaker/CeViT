# Fit the covariance-normalized EM comparator for Gaussian scores and CNN outputs.
import numpy as np

from cevit.moments import (
    conditional_moments_batched,
    cov2cor,
    minimum_eigenvalue,
    validated_data,
)

TRACE_COLUMNS = (
    "lambda_min",
    "matrix_change_frobenius",
    "adaptive_quadrature_count",
    "mc_fallback_count",
    "positive_quadrature_count",
    "lag2_change_frobenius",
)


def fit_covariance_em(
    residuals,
    gaussian_scores,
    labels,
    *,
    initial=None,
    max_iter=3000,
    tol=1e-05,
    seed=12028,
    batch_size=4096,
):
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, (int, np.integer))
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    data = validated_data(residuals, gaussian_scores, labels)
    n = len(data["x"])
    if initial is None:
        gamma = np.eye(4)
        gamma[:2, :2] = cov2cor(data["x"].T @ data["x"] / n)
    else:
        gamma = np.asarray(initial, dtype=float).copy()
    if (
        gamma.shape != (4, 4)
        or not np.isfinite(gamma).all()
        or (not np.allclose(gamma, gamma.T, atol=1e-10, rtol=0))
        or (not np.allclose(np.diag(gamma), 1, atol=1e-10, rtol=0))
    ):
        raise ValueError("initial must be a symmetric 4x4 unit-diagonal matrix")
    gamma = (gamma + gamma.T) / 2
    try:
        np.linalg.cholesky(gamma)
    except np.linalg.LinAlgError as error:
        raise ValueError("initial must be positive definite") from error
    rng = np.random.default_rng(seed)
    trace = []
    previous = None
    converged = False
    for iteration in range(1, max_iter + 1):
        second_moment = np.zeros((4, 4))
        rare = adaptive = mc = 0
        try:
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                batch = {name: values[start:stop] for (name, values) in data.items()}
                (moment, r, a, m) = conditional_moments_batched(batch, gamma, rng)
                second_moment += (stop - start) / n * moment
                rare += r
                adaptive += a
                mc += m
            new = cov2cor(second_moment)
            np.linalg.cholesky(new)
        except (ArithmeticError, np.linalg.LinAlgError, ValueError) as error:
            raise FloatingPointError(
                f"E-step/covariance update failed at iteration {iteration}: {error}"
            ) from error
        change = float(np.linalg.norm(new - gamma, ord="fro"))
        lag2 = float(np.linalg.norm(new - previous, ord="fro")) if previous is not None else np.nan
        trace.append([minimum_eigenvalue(new), change, adaptive, mc, rare, lag2])
        previous = gamma
        gamma = new
        if change < tol and mc == 0:
            converged = True
            break
    path = np.asarray(trace)
    eigenvalues = np.linalg.eigvalsh(gamma)
    schur = gamma[2:, 2:] - gamma[2:, :2] @ np.linalg.solve(gamma[:2, :2], gamma[:2, 2:])
    return dict(
        matrix=gamma,
        converged=converged,
        completed=True,
        iterations=len(path),
        stop_reason="tolerance" if converged else "iteration_limit",
        lambda_min=float(eigenvalues[0]),
        condition=float(eigenvalues[-1] / eigenvalues[0]),
        schur_lambda_min=minimum_eigenvalue(schur),
        path=path,
        trace_columns=TRACE_COLUMNS,
        path_min=float(path[:, 0].min()),
        final_change=float(path[-1, 1]),
        last_second_moment=second_moment,
        adaptive_quadrature_count=int(path[:, 2].sum()),
        mc_fallback_count=int(path[:, 3].sum()),
        batched_positive_quadrature_count=int(path[:, 4].sum()),
        algorithm="EM",
        penalty=0.0,
        eigenvalue_floor=None,
        interpretation="Conditional second moment followed by cov2cor.",
    )


def fit_em(dat, seed=12028, **kwargs):
    return fit_covariance_em(dat["x"], dat["h"], dat["y"], seed=seed, **kwargs)
