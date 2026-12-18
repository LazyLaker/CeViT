# Summarize held-out predictions, score correlations and the three estimators across synthetic data sets.
import csv
import json

import numpy as np
from scipy.special import expit, ndtri
from scipy.stats import rankdata

from cevit.paem import bvn_cdf

from .estimate import COMPARATORS
from .images import G

tri = np.triu_indices(4, 1)
components = ["12", "13", "14", "23", "24", "34"]
metrics = ["MAE_L", "MAE_R", "MAE", "ACC_L", "ACC_R", "ACC", "AUC_L", "AUC_R", "AUC", "Pair_ACC"]


def classify(s, rho):
    if rho is None:
        return (s > 0, s)
    (a, b) = expit(s).clip(1e-12, 1 - 1e-12).T
    joint = bvn_cdf(ndtri(a), ndtri(b), rho)
    pr = np.c_[1 - a - b + joint, b - joint, a - joint, joint]
    assert pr.min() >= -1e-09 and np.allclose(pr.sum(1), 1)
    label = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])[np.argmax(pr, axis=1)]
    (v00, v01, v10, v11) = np.log(pr.clip(1e-250, 1)).T
    j = np.c_[
        np.maximum(v10, v11) - np.maximum(v00, v01), np.maximum(v01, v11) - np.maximum(v00, v10)
    ]
    assert np.all(((j > 0) == label) | (np.abs(j) < 1e-10))
    return (label, j)


def auc(y, s):
    n = y.sum()
    return (rankdata(s)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def measure(y, p, rho=None):
    (lab, s) = classify(p[:, 2:], rho)
    true = y[:, 2:].astype(bool)
    right = lab == true
    stats = {
        "MAE": np.mean(abs(y[:, :2] - p[:, :2]), axis=0),
        "ACC": right.mean(0),
        "AUC": np.array([auc(u, v) for (u, v) in zip(true.T, s.T)]),
    }
    r = {}
    for k, v in stats.items():
        (r[k + "_L"], r[k + "_R"]) = v
        r[k] = np.mean(v)
    r["Pair_ACC"] = np.mean(right.all(1))
    return r


def corr(a):
    return np.corrcoef(a.T)[tri]


def collect(base, reps):
    scores = []
    perf = []
    estimates = []
    for rep in reps:
        d = base / f"rep{rep:02d}"
        with np.load(d / "cohort.npz") as z:
            ids = z["test"]
            q = z["q"][ids]
            y = z["y"][ids]
        matrices = {
            "paem": np.array(json.loads((d / "paem_estimate.json").read_text())["gamma"]),
            "oracle": G,
        }
        if (d / "estimators.json").exists():
            more = json.loads((d / "estimators.json").read_text())
            if more.get("algorithms") != COMPARATORS or more.get("rep") != rep:
                raise ValueError(
                    f"Regenerate {d}/estimators.json using --stage estimate before evaluation."
                )
            matrices.update({k: np.array(more[k]) for k in COMPARATORS})
        for name, g in matrices.items():
            estimates.append(
                dict(
                    rep=rep,
                    method=name,
                    lambda_min=np.linalg.eigvalsh(g)[0],
                    frobenius=np.linalg.norm(g - G),
                    **dict(zip(["gamma" + k for k in components], g[tri])),
                    **dict(zip(["bias" + k for k in components], (g - G)[tri])),
                )
            )
        for name in ["empirical", "paem", "oracle"]:
            with np.load(d / (name + "_test.npz")) as z:
                np.testing.assert_array_equal(z["id"], ids)
                np.testing.assert_allclose(z["y"], y, atol=1e-06)
                p = z["p"]
            fit = np.c_[p[:, :2], ndtri(expit(p[:, 2:]).clip(1e-06, 1 - 1e-06))]
            for k, a, b in zip(components, corr(q), corr(fit)):
                scores.append(dict(rep=rep, method=name, pair=k, true=a, fitted=b, diff=b - a))
            for rule in ["marginal"] if name == "empirical" else ["marginal", "bayes"]:
                rho = None if rule == "marginal" else matrices[name][2, 3]
                perf.append(dict(rep=rep, method=name, decision=rule, **measure(y, p, rho)))
    for file, rows in [("distortion", scores), ("performance", perf), ("estimates", estimates)]:
        with (base / (file + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
