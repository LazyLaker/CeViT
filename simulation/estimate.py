# Estimate PaEM for training and compare covariance-normalized EM and inverse-Wishart Gibbs on the same CNN fit.
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr, ndtri, owens_t

from cevit import paem
from estimators.em import fit_em
from estimators.gibbs import fit_gibbs

from .images import G

COMPARATORS = {"em": "cov2cor", "gibbs": "inverse_wishart_cov2cor"}
GL = paem.bvn_cdf


def fast(h, k, r):
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.sqrt(1 - r * r)
        prob = (
            (ndtr(h) + ndtr(k)) / 2
            - owens_t(h, (k / h - r) / z)
            - owens_t(k, (h / k - r) / z)
            - 0.5 * (h * k < 0)
        )
    mask = ~np.isfinite(prob) | (prob < 1e-07) | (h == 0) | (k == 0)
    if mask.any():
        prob[mask] = GL(h[mask], k[mask], r[mask])
    return prob


def estimate(rep):
    d = Path(f"rep{rep:02d}")
    with np.load(d / "empirical_train.npz") as z, np.load(d / "cohort.npz") as a:
        p = z["p"]
        idx = z["id"]
        y = a["y"][idx]
        assert np.array_equal(idx, a["train"]) and len(idx) == 9000
        assert np.allclose(a["G"], G) and np.allclose(y, z["y"])
        assert not np.intersect1d(a["test"], idx).size
    e = y[:, :2] - p[:, :2]
    sig = e.std(0, ddof=1)
    x = (e - e.mean(0)) / sig
    prob = expit(p[:, 2:]).clip(1e-06, 1 - 1e-06)
    trace = []
    (g, t) = paem.paem_gamma(
        *x.T,
        *y[:, 2:].T,
        *prob.T,
        eps_floor=0.1,
        prob_eps=1e-12,
        max_iter=700,
        damping=0.5,
        tol=1e-06,
        trace=trace,
        cdf=fast,
    )
    assert np.isfinite(g).all() and np.allclose(g, g.T) and np.allclose(np.diag(g), 1.0)
    assert (
        t["eps"] == 0.1
        and t["eigvals"][0] >= 0.1 - 1e-09
        and (abs(g[0, 1] - np.corrcoef(x.T)[0, 1]) < 1e-10)
    )
    obj = dict(
        rep=rep,
        method="paem",
        gamma_true=G.tolist(),
        gamma=g.tolist(),
        sigma=sig.tolist(),
        bias=(g - G).tolist(),
        gamma34=g[2, 3],
        lmin=t["eigvals"][0],
        fro=np.linalg.norm(g - G),
        epsilon=t["eps"],
        damping=0.5,
        n_iter=t["n_iter"],
        change=t["delta"],
        kappa=t["kappa"],
        converged=bool(t["delta"] < 1e-06),
    )
    np.savetxt(
        d / "paem_path.csv",
        trace,
        delimiter=",",
        comments="",
        header="iter,change,raw_min,kappa,raw34,updated34,min_eig",
    )
    tmp = d / "paem_estimate.tmp"
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    tmp.replace(d / "paem_estimate.json")
    print(json.dumps(obj, allow_nan=False), flush=True)


def training_scores(folder):
    with np.load(folder / "empirical_train.npz") as a:
        p, y, ids = a["p"].astype(float), a["y"].astype(float), a["id"]
    if (
        p.shape != (9000, 4)
        or y.shape != p.shape
        or ids.shape != (9000,)
        or len(np.unique(ids)) != 9000
    ):
        raise ValueError("Expected predictions for 9,000 distinct training pairs.")
    if (folder / "cohort.npz").exists():
        with np.load(folder / "cohort.npz") as a:
            if not np.array_equal(ids, a["train"]) or np.intersect1d(ids, a["test"]).size:
                raise ValueError("Predictions do not match the training split.")
            np.testing.assert_allclose(y, a["y"][ids], atol=1e-6)
    residual = y[:, :2] - p[:, :2]
    x = (residual - residual.mean(0)) / residual.std(0, ddof=1)
    h = ndtri(expit(p[:, 2:]).clip(1e-6, 1 - 1e-6))
    return dict(x=x, h=h, y=y[:, 2:])


def compare(rep):
    folder = Path(f"rep{rep:02d}")
    data = training_scores(folder)
    em = fit_em(data, seed=12028, max_iter=3000, tol=1e-5)
    gibbs = fit_gibbs(data, seed=100000 + rep, iw_seed=79000 + rep - 110)
    np.savez_compressed(
        folder / "gibbs_chain.npz",
        path=gibbs["path"],
        keep=gibbs["keep"],
        matrix=gibbs["matrix"],
        latent_seed=gibbs["latent_seed"],
        iw_seed=gibbs["iw_seed"],
    )
    np.savetxt(
        folder / "em_path.csv",
        em["path"],
        delimiter=",",
        comments="",
        header=",".join(em["trace_columns"]),
    )
    result = dict(
        rep=rep,
        algorithms=COMPARATORS,
        em=em["matrix"].tolist(),
        em_lambda=em["lambda_min"],
        em_step=em["final_change"],
        em_iterations=em["iterations"],
        em_converged=em["converged"],
        em_mc_fallbacks=em["mc_fallback_count"],
        gibbs=gibbs["matrix"].tolist(),
        gibbs_lambda=gibbs["lambda_min"],
        gibbs_settings={
            k: gibbs[k]
            for k in ("iterations", "latent_seed", "iw_seed", "burnin", "draws", "thin", "sweeps")
        },
    )
    tmp = folder / "estimators.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(folder / "estimators.json")
    print(rep, "EM", em["lambda_min"], em["stop_reason"], "Gibbs", gibbs["lambda_min"], flush=True)
