# Check estimation, image construction, both copula losses and prediction sets with synthetic data only.
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import invwishart

from cevit.moments import cov2cor, latent_start, latent_sweeps, target_from_x
from cevit.paem import fit_paem_batched
from estimators.em import fit_em
from estimators.gibbs import fit_gibbs
from simulation.toy import generate


def check_estimators():
    cfg = json.loads((Path(__file__).parent / "simulation/toy_designs.json").read_text())[0]
    data = generate(cfg, 128, cfg["seed_start"])
    em = fit_em(data, seed=12028, max_iter=3)
    np.testing.assert_allclose(em["matrix"], cov2cor(em["last_second_moment"]))
    pa = fit_paem_batched(data, 0.1, 12028, iterations=3)
    assert em["lambda_min"] > 0 and pa["lambda_min"] >= 0.1 - 1e-09
    gibbs = fit_gibbs(data, seed=42, iw_seed=83, draws=3, burnin=4)
    z = latent_sweeps(latent_start(data), target_from_x(data["x"]), data, np.random.default_rng(42))
    u = np.column_stack((data["x"], z))
    sigma = invwishart.rvs(
        df=len(u) + 5, scale=np.eye(4) + u.T @ u, random_state=np.random.default_rng(83)
    )
    np.testing.assert_allclose(gibbs["path"][0], cov2cor(sigma))
    np.testing.assert_array_equal(gibbs["keep"], [7, 11, 15])
    np.testing.assert_allclose(gibbs["matrix"], gibbs["path"][7::4].mean(axis=0))
    assert np.all(np.linalg.eigvalsh(gibbs["path"]) > 0)
    np.testing.assert_allclose(np.diagonal(gibbs["path"], axis1=1, axis2=2), 1)
    print("Estimator checks passed.")


def check_models():
    import torch

    from papila.evaluate import conformal
    from papila.loss import GaussianCopulaNLL
    from simulation.images import G, latent, render
    from simulation.loss import parametricLoss
    from simulation.network import Net

    torch.manual_seed(42)
    torch.set_num_threads(1)
    b = latent(110)
    x = torch.tensor(render(110, b, count=6), dtype=torch.float32) / 255
    y = torch.tensor(b["y"][:6], dtype=torch.float32)
    net = Net()
    p = net(x)
    yp = torch.stack((p[:, 2].sigmoid(), p[:, 0], p[:, 3].sigmoid(), p[:, 1]))
    g = torch.tensor(G)
    loss = parametricLoss()(
        yp,
        y[:, [2, 0, 3, 1]].T,
        g[:2, :2],
        g[2:, 2:],
        g[2:, :2],
        torch.tensor(1.0),
        torch.tensor(1.0),
    )
    loss.backward()
    assert torch.isfinite(loss) and all((torch.isfinite(t.grad).all() for t in net.parameters()))
    scores = torch.randn(4, 4, dtype=torch.double, requires_grad=True)
    criterion = GaussianCopulaNLL(2, 2)
    a = torch.tensor(
        [[0.2, -0.1, 0, 1], [0.2, 0.4, 1, 1], [0.5, 0, 0, 0], [0.3, 0.1, 1, 0]], dtype=torch.double
    )
    torch.autograd.gradcheck(lambda p: criterion(p[:, :2], p[:, 2:], a[:, :2], a[:, 2:], g), scores)
    rows = list(
        conformal(
            np.arange(42),
            0,
            0,
            b["y"][:42, 2:].astype(int),
            b["u"][:42, :2],
            np.full((42, 4), 0.25),
            G[0, 1],
        )
    )
    assert len(rows) == 4 and all((a["coverage"] == 100 and a["size"] == 4 for a in rows))
    print("Synthetic checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--estimators-only", action="store_true")
    args = parser.parse_args()
    check_estimators()
    if not args.estimators_only:
        check_models()
