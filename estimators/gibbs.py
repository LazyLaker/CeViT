# Impute the binary latent coordinates and normalize each inverse-Wishart covariance draw.
import numpy as np
from scipy.stats import invwishart

from cevit.moments import (
    cov2cor,
    diagnostics,
    latent_start,
    latent_sweeps,
    target_from_x,
    validated_data,
)


def fit_gibbs(dat, seed=12028, *, iw_seed=None, burnin=400, draws=200, thin=4, sweeps=3):
    for name, value in (("burnin", burnin), ("draws", draws), ("thin", thin), ("sweeps", sweeps)):
        minimum = 0 if name == "burnin" else 1
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"Invalid {name}: {value}")
    if iw_seed is None:
        iw_seed = seed + 1
    if seed == iw_seed:
        raise ValueError("Use different seeds for the latent and covariance draws.")
    data = validated_data(dat["x"], dat["h"], dat["y"])
    latent_rng = np.random.default_rng(seed)
    iw_rng = np.random.default_rng(iw_seed)
    n = len(data["x"])
    z = latent_start(data)
    gamma = target_from_x(data["x"])
    complete = np.empty((n, 4))
    complete[:, :2] = data["x"]
    path = np.empty((burnin + thin * draws, 4, 4))
    prior_scale = np.eye(4)
    for t in range(len(path)):
        z = latent_sweeps(z, gamma, data, latent_rng, sweeps)
        complete[:, 2:] = z
        scale = prior_scale + complete.T @ complete
        covariance = invwishart.rvs(df=n + 5, scale=scale, random_state=iw_rng)
        gamma = cov2cor(covariance)
        np.linalg.cholesky(gamma)
        path[t] = gamma
    keep = np.arange(burnin + thin - 1, len(path), thin)
    estimate = path[keep].mean(axis=0)
    return dict(
        **diagnostics(estimate),
        iterations=len(path),
        path=path,
        keep=keep,
        latent_seed=seed,
        iw_seed=iw_seed,
        burnin=burnin,
        draws=draws,
        thin=thin,
        sweeps=sweeps,
    )
