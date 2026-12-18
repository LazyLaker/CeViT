# Train the shared CNN and save empirical, PaEM and oracle predictions.
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from .images import design
from .loss import parametricLoss

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(k):
    random.seed(k)
    np.random.seed(k)
    torch.manual_seed(k)
    torch.cuda.manual_seed_all(k)


def save(d, obj):
    t = d.with_suffix(".tmp")
    t.write_text(json.dumps(obj, indent=2, allow_nan=False))
    t.replace(d)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i, j in [(1, 32), (32, 64), (64, 128)]:
            layers.extend(
                [
                    nn.Conv2d(i, j, 3, padding=1, bias=False),
                    nn.BatchNorm2d(j),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
        self.base = nn.Sequential(
            *layers, nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(128 * 16, 256), nn.ReLU()
        )
        self.cls = nn.Linear(256, 1)
        self.reg = nn.Linear(256, 1)

    def forward(self, x):
        h = self.base(x.flatten(0, 1).unsqueeze(1))
        return torch.cat([self.reg(h).reshape(-1, 2), self.cls(h).reshape(-1, 2)], 1)


def setup(rep):
    seed_all(20261213 + rep)
    d = Path(f"rep{rep:02d}")
    with np.load(d / "cohort.npz") as f:
        assert np.array_equal(f["G"], design()[0])
        x = torch.as_tensor(f["X"], device=DEVICE, dtype=torch.float32)
        assert tuple(x.shape) == (15000, 2, 81, 81)
        y = torch.as_tensor(f["y"], dtype=torch.float32, device=DEVICE)
        ids = {k: torch.as_tensor(f[k], device=DEVICE) for k in ("train", "val", "test")}
        assert [len(v) for v in ids.values()] == [9000, 3000, 3000]
        assert torch.equal(
            torch.cat(list(ids.values())).sort().values, torch.arange(15000, device=DEVICE)
        )
    net = Net().to(DEVICE)
    return (d, x, y, ids, net)


def values(y, p):
    z = expit(p[:, 2:])
    yt = y[:, 2:].astype(int)
    a = []
    for j in range(2):
        n = int(yt[:, j].sum())
        a.append(
            float((rankdata(z[:, j])[yt[:, j] == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))
        )
    return dict(
        mae=np.abs(p[:, :2] - y[:, :2]).mean(0).tolist(),
        acc=((z > 0.5) == yt).mean(0).tolist(),
        auc=a,
        pair_acc=float(np.all((z > 0.5) == yt, axis=1).mean()),
    )


@torch.no_grad()
def pred(net, x, idx):
    net.eval()
    return torch.cat([net(x[k].float() / 255) for k in idx.split(72)])


def marginal(p, y, factor=1.0):
    return 2 * (
        F.mse_loss(p[:, :2], y[:, :2])
        + factor * F.binary_cross_entropy_with_logits(p[:, 2:], y[:, 2:])
    )


def fit(bundle, stage, rep, G=None, sig=None):
    (d, x, y, ids, net) = bundle
    if (d / (stage + ".json")).exists():
        return
    warm = stage == "empirical"
    if not warm:
        net.load_state_dict(
            torch.load(d / "empirical.pt", map_location=DEVICE, weights_only=True), strict=True
        )
    seed_all(11000 + rep if warm else 12000 + rep)
    params = {k: p for (k, p) in net.named_parameters() if p.requires_grad}
    print(rep, stage, "tunable", sum((p.numel() for p in params.values())), flush=True)
    opt = torch.optim.AdamW(
        params.values(), lr=0.001 if warm else 0.0001, weight_decay=0.01, fused=DEVICE == "cuda"
    )
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 2, gamma=0.9)
    if not warm and stage != "continued":
        g = torch.tensor(G, dtype=torch.float64, device=DEVICE)
        s = torch.tensor(sig, dtype=torch.float64, device=DEVICE)
        criterion = parametricLoss()

        def objective(p, a):
            yp = torch.stack((p[:, 2].sigmoid(), p[:, 0], p[:, 3].sigmoid(), p[:, 1]))
            return criterion(yp, a[:, [2, 0, 3, 1]].T, g[:2, :2], g[2:, 2:], g[2:, :2], s[0], s[1])
    else:
        objective = marginal
    best_loss = float("inf")
    history = []
    tr = ids["train"]
    va = ids["val"]
    ids["test"]
    for epoch in range(1, 16 if warm else 21):
        t = time.monotonic()
        net.train()
        losses = []
        for j, k in enumerate(tr[torch.randperm(len(tr), device=DEVICE)].split(24)):
            opt.zero_grad(set_to_none=True)
            p = net(x[k].float() / 255)
            loss = objective(p, y[k])
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            if j == 0 or (j + 1) % 125 == 0:
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite train loss")
                print(
                    rep,
                    stage,
                    "epoch",
                    epoch,
                    "step",
                    j + 1,
                    "loss",
                    float(loss),
                    "elapsed",
                    round(time.monotonic() - t, 2),
                    flush=True,
                )
        scheduler.step()
        vl = float(marginal(pred(net, x, va), y[va], 10.0 if warm else 1.0))
        tl = float(torch.stack(losses).mean()) / (1 if warm or stage == "continued" else 24)
        assert np.isfinite(vl + tl)
        if vl < best_loss:
            best_loss = vl
            best_epoch = epoch
            tmp = d / (stage + ".pt.part")
            torch.save(net.state_dict(), tmp)
            tmp.replace(d / (stage + ".pt"))
        history.append(
            dict(
                epoch=epoch,
                train=tl,
                validation=vl,
                best_epoch=best_epoch,
                sec=time.monotonic() - t,
            )
        )
        save(d / (stage + "_history.json"), history)
        print(rep, stage, history[-1], flush=True)
    net.load_state_dict(
        torch.load(d / (stage + ".pt"), map_location=DEVICE, weights_only=True), strict=True
    )
    for key in ["train", "test"] if warm else ["test"]:
        idx = ids[key]
        a = y[idx].cpu().numpy().astype(float)
        p = pred(net, x, idx).cpu().numpy().astype(float)
        np.savez(d / (stage + "_" + key + ".npz"), id=idx.cpu().numpy(), y=a, p=p)
    result = dict(rep=rep, method=stage, best_epoch=best_epoch, best_val=best_loss, **values(a, p))
    save(d / (stage + ".json"), result)
    print("DONE", result, flush=True)
