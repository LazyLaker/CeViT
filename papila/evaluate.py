# Evaluate held-out predictions, training-only threshold selection and bilateral split conformal sets.
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import f1_score, roc_auc_score

METHODS = {
    "empirical": "Empirical",
    "cecnn": "CeCNN",
    "uncertainty": "Uncertainty",
    "imtl": "IMTL",
    "copula": "CeViT",
}


def choose_threshold(scores, labels):
    s = np.asarray(scores, dtype=float).ravel()
    y = np.asarray(labels, dtype=int).ravel()
    assert np.isfinite(s).all() and set(y) <= {0, 1}
    u = np.unique(s)
    candidates = np.unique(np.r_[np.nextafter(u[0], -np.inf), u, 0.0])
    correct = np.array([np.sum((s > t) == y) for t in candidates])
    best = candidates[correct == correct.max()]
    t = float(sorted(best, key=lambda v: (abs(v), v))[0])
    return (
        t,
        dict(
            n_patients=len(scores),
            n_eyes=len(s),
            train_acc=float(correct.max() / len(s)),
            train_acc_threshold_zero=float(np.mean((s > 0) == y)),
            n_tied_candidates=len(best),
            tie_rule="closest to zero, then smaller threshold",
            prediction_rule="decision_score > threshold",
        ),
    )


def metrics(y, z, pred, err, target):
    result = {"pair_acc": 100 * np.mean((pred == y).all(1))}
    for j, eye in enumerate(["left", "right"]):
        (t, s) = (y[:, j], z[:, j])
        values = dict(
            mae=np.abs(err[:, j]).mean(),
            mape=100 * np.abs(err[:, j] / target[:, j]).mean(),
            acc=100 * (pred[:, j] == t).mean(),
            auc=roc_auc_score(t, s),
            f1=f1_score(t, pred[:, j], zero_division=0),
        )
        for level in (90, 95):
            k = (int(t.sum()) * level + 99) // 100
            cut = np.sort(s[t == 1])[-k]
            values[f"spec{level}"] = 100 * (s[t == 0] < cut).mean()
            values[f"sens{level}"] = 100 * (s[t == 1] >= cut).mean()
        result.update({f"{name}_{eye}": v for (name, v) in values.items()})
    for k in values:
        result[k] = (result[k + "_left"] + result[k + "_right"]) / 2
    return result


def conformal(ids, seed, fold, y, err, q, rho):
    rng = np.random.default_rng(np.random.SeedSequence([20261204, seed, fold]))
    halves = np.array_split(np.argsort(ids)[rng.permutation(len(ids))], 2)
    v = (err[:, 0] ** 2 - 2 * rho * err.prod(1) + err[:, 1] ** 2) / (1 - rho**2)
    t = 2 * y[:, 0] + y[:, 1]
    for h, cal in enumerate(halves):
        ev = halves[1 - h]
        for level in (90, 95):
            k = ((len(cal) + 1) * level + 99) // 100 - 1
            cut = np.sort(np.r_[1 - q[cal, t[cal]], np.inf])[k]
            a = np.sort(np.r_[v[cal], np.inf])[k]
            sets = 1 - q[ev] <= cut
            sets[np.arange(len(ev)), q[ev].argmax(1)] = True
            sizes = sets.sum(1)
            yield dict(
                level=level,
                half=h,
                n=len(ev),
                coverage=100 * sets[np.arange(len(ev)), t[ev]].mean(),
                size=sizes.mean(),
                singleton=100 * (sizes == 1).mean(),
                reg_coverage=100 * (v[ev] <= a).mean(),
                area=np.pi * a * np.sqrt(1 - rho**2),
            )


def evaluate(root, seeds, folds, tune=True):
    m = json.loads((root / "manifest.json").read_text())
    performance = []
    regions = []
    for seed in seeds or m["seeds"]:
        for method, label in METHODS.items():
            pool = {}
            for f in folds:
                folder = root / f"seed{seed}" / f"fold{f}"
                directory = folder / method
                split = m["splits"][str(seed)][f]
                if tune:
                    with np.load(directory / "training_scores.npz") as a:
                        np.testing.assert_array_equal(
                            a["labels"], [m["cohort"][i]["glaucoma"] for i in split["train"]]
                        )
                        threshold = choose_threshold(a["scores"], a["labels"])[0]
                with np.load(directory / "test_predictions.npz") as a:
                    ids = a["patient_ids"]
                    np.testing.assert_array_equal(
                        ids, [m["cohort"][i]["patient_id"] for i in split["test"]]
                    )
                    y = a["labels"][:, 2:].astype(int)
                    p = a["outputs"].astype(float)
                    err = (a["labels"][:, :2] - p[:, :2]) * a["vCDR_sd"]
                    target = a["labels"][:, :2] * a["vCDR_sd"] + a["vCDR_mean"]
                    if method == "copula":
                        q = a["joint_probabilities"]
                        z = a["decision_scores"]
                        default = a["bayes_labels"]
                        rho = json.loads((folder / "parameters.json").read_text())["gamma"][0][1]
                    else:
                        z = p[:, 2:]
                        default = z > 0
                        (l, r) = expit(z).T
                        q = np.c_[(1 - l) * (1 - r), (1 - l) * r, l * (1 - r), l * r]
                        rho = 0.0
                for stats in conformal(ids, seed, f, y, err, q, rho):
                    regions.append(dict(seed=seed, method=label, fold=f, **stats))
                rules = [("default", 0, default)]
                if tune:
                    rules.append(("tuned", threshold, z > threshold))
                for rule, cut, pred in rules:
                    batch = (y, z, pred, err, target)
                    performance.append(
                        dict(
                            seed=seed,
                            method=label,
                            fold=f,
                            rule=rule,
                            threshold=cut,
                            **metrics(*batch),
                        )
                    )
                    pool.setdefault(rule, []).append(batch)
            if sorted(folds) == list(range(5)):
                for rule, blocks in pool.items():
                    full = [np.vstack(x) for x in zip(*blocks)]
                    performance.append(
                        dict(
                            seed=seed,
                            method=label,
                            fold="OOF",
                            rule=rule,
                            threshold=None,
                            **metrics(*full),
                        )
                    )
    return (pd.DataFrame(performance), pd.DataFrame(regions))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/papila"))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--folds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    parser.add_argument("--default-only", action="store_true")
    args = parser.parse_args()
    (perf, regions) = evaluate(args.output, args.seeds, args.folds, not args.default_only)
    perf.to_csv(args.output / "performance.csv", index=False)
    regions.to_csv(args.output / "conformal_halves.csv", index=False)
    assert regions.n.nunique() == 1
    regions.groupby(["seed", "method", "level"])[
        ["coverage", "size", "singleton", "reg_coverage", "area"]
    ].mean().to_csv(args.output / "conformal.csv")


if __name__ == "__main__":
    main()
