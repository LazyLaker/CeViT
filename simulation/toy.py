# Simulate perturbed Gaussian scores and compare inverse-Wishart Gibbs, covariance-normalized EM and PaEM across the toy designs.
import argparse
import csv
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cevit.moments import PAIRS
from cevit.paem import fit_paem_batched
from estimators.em import fit_em
from estimators.gibbs import fit_gibbs


def generate(p, n, seed):
    rng = np.random.default_rng(seed)
    size = max(2000, n)
    q = np.asarray(p["mean"]) + np.sqrt(p["variance"]) * (
        rng.normal(size=(size, 4))[:n] @ np.linalg.cholesky(p["R"]).T
    )
    u = rng.normal(size=(size, 4))[:n] @ np.linalg.cholesky(p["Gamma"]).T
    M = rng.normal(size=(size, 4))[:n] @ np.linalg.cholesky(p["M"]).T
    qhat = np.asarray(p["alpha"]) * q + np.asarray(p["s"]) * M
    yreg = q[:, :2] + u[:, :2]
    residual = yreg - qhat[:, :2]
    scales = np.sqrt(np.mean(residual**2, axis=0))
    return dict(
        q=q,
        u=u,
        M=M,
        qhat=qhat,
        yreg=yreg,
        x=residual / scales,
        h=qhat[:, 2:],
        y=(q[:, 2:] + u[:, 2:] > 0).astype(int),
        scales=scales,
    )


def run_case(job):
    p, n, rep, methods, quick = job
    seed = p["seed_start"] + rep
    dat = generate(p, n, seed)
    if any(not np.isfinite(dat[k]).all() for k in ("x", "y", "h")):
        raise FloatingPointError("Nonfinite toy inputs")
    maxit = 4 if quick else 3000
    entries = []
    for method in methods:
        row = dict(
            design=p["gamma_id"],
            concordance=p["target_concordance"],
            w=p["w"],
            n=n,
            rep=rep,
            method=method,
            seed=seed,
        )
        try:
            if method == "EM":
                result = fit_em(dat, seed=12028, max_iter=maxit, tol=1e-5)
                row["algorithm"] = "cov2cor"
            elif method == "PaEM":
                result = fit_paem_batched(dat, 0.1, 12028, iterations=maxit, tol=1e-5)
                row["algorithm"] = "paem"
            elif method == "Gibbs":
                result = fit_gibbs(
                    dat,
                    seed=seed + 100000,
                    iw_seed=seed + 200000,
                    burnin=4 if quick else 400,
                    draws=3 if quick else 200,
                )
                row["algorithm"] = "inverse_wishart_cov2cor"
            else:
                raise ValueError(f"Unknown method {method}")
            g = result["matrix"]
            if not np.isfinite(g).all():
                raise FloatingPointError("Nonfinite correlation estimate")
            row.update(
                iterations=result["iterations"],
                converged=result.get("converged", ""),
                lambda_min=np.linalg.eigvalsh(g)[0],
                frobenius=np.linalg.norm(g - p["Gamma"]),
            )
            row.update({f"gamma{i + 1}{j + 1}": g[i, j] for i, j in PAIRS})
        except (ArithmeticError, np.linalg.LinAlgError, ValueError) as error:
            row["error"] = str(error)
        entries.append(row)
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/toy.csv"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    names = ["EM", "PaEM", "Gibbs"]
    parser.add_argument("--methods", choices=names, nargs="+", default=names)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    configs = json.loads(Path(__file__).with_name("toy_designs.json").read_text())
    cases = itertools.product(configs, (1000, 2000), range(20))
    jobs = [
        (p, n, r, args.methods, args.quick)
        for p, n, r in itertools.islice(cases, 1 if args.quick else args.limit)
    ]
    columns = (
        [
            "design",
            "concordance",
            "w",
            "n",
            "rep",
            "seed",
            "method",
            "algorithm",
            "iterations",
            "converged",
            "lambda_min",
            "frobenius",
        ]
        + [f"gamma{i + 1}{j + 1}" for i, j in PAIRS]
        + ["error"]
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with (
        args.output.open("x", newline="") as f,
        ProcessPoolExecutor(max_workers=args.workers) as pool,
    ):
        wr = csv.DictWriter(f, fieldnames=columns)
        wr.writeheader()
        rows = pool.map(run_case, jobs) if args.workers > 1 else map(run_case, jobs)
        for i, batch in enumerate(rows, 1):
            wr.writerows(batch)
            f.flush()
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} data sets", flush=True)


if __name__ == "__main__":
    main()
