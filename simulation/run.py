# Run the paired image simulation, fit the three prediction models and evaluate the selected replicates.
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .estimate import compare, estimate
from .evaluate import collect
from .images import G, generate


def train(rep):
    from .network import fit, save, setup

    bundle = setup(rep)
    d = bundle[0]
    fit(bundle, "empirical", rep)
    estimate(rep)
    par = json.loads((d / "paem_estimate.json").read_text())
    assert np.array_equal(G, par["gamma_true"])
    for method, mat in [("paem", np.array(par["gamma"])), ("oracle", G)]:
        save(
            d / (method + "_inputs.json"),
            dict(
                rep=rep,
                method=method,
                gamma=mat.tolist(),
                sigma=par["sigma"],
                seed=12000 + rep,
                empirical_sha256=hashlib.sha256((d / "empirical.pt").read_bytes()).hexdigest(),
            ),
        )
        fit(bundle, method, rep, mat, par["sigma"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/images"))
    parser.add_argument("--reps", nargs="+", type=int, default=list(range(110, 125)))
    parser.add_argument(
        "--stage", choices=["data", "train", "estimate", "evaluate", "all"], default="all"
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    os.chdir(args.output)
    if args.stage in ["all", "train"]:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    for rep in args.reps:
        if args.stage in ["all", "data", "train"] and (
            not Path(f"rep{rep:02d}/cohort.npz").exists()
        ):
            generate("main", rep)
        if args.stage in ["all", "train"]:
            train(rep)
        if args.stage in ["all", "estimate"]:
            compare(rep)
    if args.stage in ["evaluate", "all", "train"]:
        collect(Path.cwd(), args.reps)


if __name__ == "__main__":
    main()
