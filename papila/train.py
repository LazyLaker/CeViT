# Fine-tune shared RETFound with LoRA and compare five losses on paired vCDR and confirmed glaucoma.
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, LoraModel
from PIL import Image
from scipy.special import ndtri
from scipy.stats import multivariate_normal
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import Dinov2Model

from cevit.paem import paem_gamma

from .loss import GaussianCopulaNLL


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        writer(handle)
    temporary.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def trainable_state(model):
    return {
        key: value.detach().cpu().clone()
        for (key, value) in model.named_parameters()
        if value.requires_grad
    }


def load_trainable(model, state):
    expected = {key for (key, value) in model.named_parameters() if value.requires_grad}
    if set(state) != expected:
        raise RuntimeError("Trainable checkpoint parameter names differ")
    (missing, unexpected) = model.load_state_dict(state, strict=False)
    if unexpected or expected.intersection(missing):
        raise RuntimeError("Could not restore all trainable parameters")


def serial(x):
    if isinstance(x, dict):
        return {k: serial(v) for (k, v) in x.items()}
    if isinstance(x, (list, tuple)):
        return [serial(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def write(path, x):
    atomic(
        path, lambda h: h.write((json.dumps(serial(x), indent=2, allow_nan=False) + "\n").encode())
    )


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        base = Dinov2Model.from_pretrained(str(WEIGHTS), local_files_only=True)
        config = LoraConfig(
            r=4, lora_alpha=8, target_modules=["query", "value"], lora_dropout=0.1, bias="none"
        )
        self.model = LoraModel(base, config, "LoRa")
        self.fc_classification = nn.Linear(base.config.hidden_size, 1)
        self.fc_regression = nn.Linear(base.config.hidden_size, 1)
        for module in self.modules():
            if hasattr(module, "lora_alpha") and hasattr(module, "scaling"):
                for name in module.lora_alpha:
                    module.lora_alpha[name] = 4
                    module.scaling[name] = 4 / module.r[name]

    def forward(self, images):
        self.shared_features = [self.model.model(pixel_values=x).pooler_output for x in images]
        al = torch.cat([self.fc_regression(h) for h in self.shared_features], 1)
        logits = torch.cat([self.fc_classification(h) for h in self.shared_features], 1)
        return torch.cat([al, logits], 1)


class Pairs(Dataset):
    def __init__(self, rows, idx, mean, sd, augment=False):
        self.rows = rows
        self.idx = idx
        self.mean = mean
        self.sd = sd
        self.augment = augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        r = self.rows[self.idx[j]]
        xx = []
        for eye in ["left", "right"]:
            with Image.open(DATA / r[eye]) as im:
                a = np.array(
                    im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR), copy=True
                )
            x = torch.from_numpy(a).permute(2, 0, 1).float() / 255
            if self.augment and torch.rand(()) < 0.5:
                x = x.flip(-1)
            xx.append(
                (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None])
                / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
            )
        al = np.array([np.nan if a is None else a for a in r["vcdr"]])
        al = (al - self.mean) / self.sd
        return (xx, torch.tensor(np.r_[al, r["glaucoma"]], dtype=torch.float32))


def batches(rows, idx, mean, sd, seed, augment=False):
    return DataLoader(
        Pairs(rows, idx, mean, sd, augment),
        batch_size=24,
        shuffle=augment,
        drop_last=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(seed),
    )


def tasks(p, y):
    mask = torch.isfinite(y[:, :2])
    safe = torch.nan_to_num(y[:, :2])
    mse = ((p[:, :2] - safe).square() * mask).sum() / mask.sum().clamp_min(1)
    return torch.stack([mse, nn.functional.binary_cross_entropy_with_logits(p[:, 2:], y[:, 2:])])


class Weighting(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.scale = nn.Parameter(torch.zeros(2))
        self.last = {}

    def forward(self, p, y):
        loss = tasks(p, y)
        if self.method == "uncertainty":
            return (
                0.5 * (-self.scale[0]).exp() * loss[0]
                + 0.5 * self.scale[0]
                + (-self.scale[1]).exp() * loss[1]
                + 0.5 * self.scale[1]
            )
        self.scaled = self.scale.exp() * loss - self.scale
        return self.scaled.sum()

    def backward_imtl(self, model, loss):
        features = tuple(model.shared_features)
        gg = [torch.autograd.grad(self.scaled[j], features, retain_graph=True) for j in range(2)]
        norms = torch.stack(
            [torch.cat([g.detach().reshape(-1) for g in group]).double().norm() for group in gg]
        )
        alpha = (
            norms.flip(0) / norms.sum() if bool((norms > 0).all()) else torch.ones_like(norms) / 2
        )
        heads = list(model.fc_regression.parameters()) + list(model.fc_classification.parameters())
        torch.autograd.backward(loss, inputs=heads + list(self.parameters()), retain_graph=True)
        combined = [
            sum((alpha[j].to(gs[j].dtype) * gs[j].detach() for j in range(2))) for gs in zip(*gg)
        ]
        torch.autograd.backward(features, grad_tensors=combined)
        self.last = {"alpha": alpha.cpu().tolist()}


class MixedNLL:
    def __init__(self, params, device):
        self.g = torch.tensor(params["gamma"], device=device, dtype=torch.float64)
        self.sigma = torch.tensor(params["sigma"], device=device, dtype=torch.float64)
        self.criteria = {k: GaussianCopulaNLL(k, 2, reduction="sum") for k in range(3)}

    def __call__(self, p, y):
        mask = torch.isfinite(y[:, :2])
        total = p.sum() * 0
        for pattern in [(False, False), (False, True), (True, False), (True, True)]:
            rows = (mask == torch.tensor(pattern, device=p.device)).all(1)
            if not rows.any():
                continue
            obs = [j for (j, v) in enumerate(pattern) if v]
            indices = obs + [2, 3]
            sub = p[rows]
            labels = y[rows]
            total = total + self.criteria[len(obs)](
                sub[:, obs],
                sub[:, 2:],
                labels[:, obs],
                labels[:, 2:],
                self.g[indices][:, indices],
                self.sigma[obs],
            )
        return total / len(y)


def cecnn_loss(p, y, params):
    rho = params["rho"]
    sigma = params["sigma"]
    mask = torch.isfinite(y[:, :2])
    safe = torch.nan_to_num(y[:, :2])
    z = (safe.double() - p[:, :2].double()) / sigma
    q = torch.special.ndtri(torch.sigmoid(p[:, 2:].double()).clamp(1e-07, 1 - 1e-07))
    cond = (q + rho * z) / np.sqrt(1 - rho * rho)
    full = 0.5 * z.square() - torch.special.log_ndtr((2 * y[:, 2:] - 1) * cond)
    marginal = nn.functional.binary_cross_entropy_with_logits(
        p[:, 2:], y[:, 2:], reduction="none"
    ).double()
    return torch.where(mask, full, marginal).sum(1).mean()


@torch.inference_mode()
def predict(net, dl):
    net.eval()
    pp = []
    yy = []
    for x, y in dl:
        pp.append(net([z.cuda() for z in x]).cpu())
        yy.append(y)
    return (torch.cat(pp), torch.cat(yy))


def classification(prob, y, labels=None, score=None):
    labels = prob > 0.5 if labels is None else labels
    score = prob if score is None else score
    out = {}
    for j, eye in enumerate(["left", "right"]):
        t = y[:, j].astype(int)
        h = labels[:, j].astype(bool)
        out[eye] = dict(
            acc=float((h == t).mean()),
            auc=float(roc_auc_score(t, score[:, j])) if len(np.unique(t)) == 2 else None,
            f1=float(f1_score(t, h, zero_division=0)),
            auprc=float(average_precision_score(t, score[:, j])),
            sensitivity=float(h[t == 1].mean()) if t.sum() else None,
            specificity=float((~h[t == 0]).mean()) if (t == 0).sum() else None,
        )
    out["average"] = {
        k: float(np.mean([out[e][k] for e in ["left", "right"]]))
        for k in ["acc", "auc", "f1", "auprc"]
        if all((out[e][k] is not None for e in ["left", "right"]))
    }
    return out


def report(p, y, mean, sd, params=None):
    p = p.numpy().astype(float)
    y = y.numpy().astype(float)
    prob = 1 / (1 + np.exp(-p[:, 2:]))
    result = {
        "regression_target": "vCDR (mean of two expert ratios)",
        "marginal": classification(prob, y[:, 2:]),
    }
    for j, e in enumerate(["left", "right"]):
        obs = np.isfinite(y[:, j])
        truth = y[obs, j] * sd[j] + mean[j]
        pred = p[obs, j] * sd[j] + mean[j]
        result[e] = dict(
            mae=float(abs(pred - truth).mean()),
            mape=float((abs(pred - truth) / truth).mean() * 100),
            observed_vCDR=int(obs.sum()),
            classification_n=len(y),
        )
    result["average"] = {
        k: float(np.mean([result[e][k] for e in ["left", "right"]])) for k in ["mae", "mape"]
    }
    if params is not None:
        g = np.array(params["gamma"])[2:, 2:]
        threshold = ndtri(1 - np.clip(prob, 1e-10, 1 - 1e-10))
        p00 = multivariate_normal.cdf(threshold, cov=g, maxpts=1000000, abseps=1e-09, releps=1e-09)
        p00 = np.clip(
            p00, np.maximum(0, 1 - prob.sum(1)), np.minimum(1 - prob[:, 0], 1 - prob[:, 1])
        )
        q = np.c_[p00, 1 - prob[:, 0] - p00, 1 - prob[:, 1] - p00, prob.sum(1) + p00 - 1]
        patterns = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        labels = patterns[q.argmax(1)]
        pos = np.stack([q[:, patterns[:, j] == 1].max(1) for j in range(2)], 1)
        neg = np.stack([q[:, patterns[:, j] == 0].max(1) for j in range(2)], 1)
        score = np.log(np.maximum(pos, 1e-300)) - np.log(np.maximum(neg, 1e-300))
        assert np.allclose(q.sum(1), 1) and np.array_equal(score > 0, labels)
        result["bayes"] = classification(prob, y[:, 2:], labels, score)
        return (result, dict(joint_probabilities=q, bayes_labels=labels, decision_scores=score))
    return (result, {})


def estimate_params(net, dl, out):
    (p, y) = predict(net, dl)
    pp = p.numpy().astype(float)
    yy = y.numpy().astype(float)
    sig = np.nanstd(yy[:, :2] - pp[:, :2], axis=0, ddof=1)
    complete = np.isfinite(yy[:, :2]).all(1)
    e = (yy[complete, :2] - pp[complete, :2]) / sig
    prob = torch.sigmoid(p[:, 2:].double()).numpy()
    (gamma, info) = paem_gamma(
        e[:, 0],
        e[:, 1],
        yy[complete, 2],
        yy[complete, 3],
        prob[complete, 0],
        prob[complete, 1],
        eps_floor=0.1,
        max_iter=1000,
        tau_fraction=1 - 1e-06,
    )
    if not np.isfinite(gamma).all() or np.linalg.eigvalsh(gamma)[0] <= 0:
        raise RuntimeError("Invalid PaEM Gamma")
    mask = np.isfinite(yy[:, :2])
    rho = float(np.corrcoef(yy[:, :2][mask], ndtri(np.clip(prob, 1e-07, 1 - 1e-07))[mask])[0, 1])
    csig = float(np.std((yy[:, :2] - pp[:, :2])[mask], ddof=1))
    if not abs(rho) < 1:
        raise RuntimeError("Invalid CeCNN rho")
    params = dict(
        gamma=gamma,
        sigma=sig,
        paem_info=info,
        paem_complete_train_patients=int(complete.sum()),
        train_patients=len(y),
        cecnn=dict(
            rho=rho,
            sigma=csig,
            observed_eyes=int(mask.sum()),
            estimator="CeCNN eq7 pooled observed eyes",
        ),
    )
    write(out / "parameters.json", params)
    return serial(params)


def fit(net, dl, out, method, params=None):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "finished.json").exists():
        load_trainable(net, torch.load(out / "final.pt", weights_only=True)["state_dict"])
        return
    weight = Weighting(method).cuda() if method in ["uncertainty", "imtl"] else None
    modelparams = [p for p in net.parameters() if p.requires_grad]
    groups = [dict(params=modelparams, lr=0.0001, weight_decay=0.01)]
    if weight is not None:
        groups.append(dict(params=weight.parameters(), lr=0.001, weight_decay=0.0))
    opt = torch.optim.AdamW(groups)
    allparams = modelparams + ([] if weight is None else list(weight.parameters()))
    criterion = MixedNLL(params, "cuda") if method == "copula" else None
    epochs = 10 if method == "empirical" else 5
    start = 1
    history = []
    if (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", weights_only=True)
        load_trainable(net, saved["state_dict"])
        opt.load_state_dict(saved["optimizer"])
        if weight is not None:
            weight.load_state_dict(saved["weighting"])
        start = saved["epoch"] + 1
        history = saved["history"]
    for ep in range(start, epochs + 1):
        seed_all(int(out.parent.parent.name[4:]) * 100 + ep)
        dl.generator.manual_seed(100000 + ep)
        net.train()
        total = 0.0
        base = 0.0
        n = 0
        begin = time.time()
        write(
            out / "status.json",
            dict(
                epoch=ep, epochs=epochs, method=method, gpu=os.environ.get("CUDA_VISIBLE_DEVICES")
            ),
        )
        for step, (x, y) in enumerate(dl):
            opt.zero_grad(set_to_none=True)
            y = y.cuda()
            p = net([z.cuda() for z in x])
            t = tasks(p, y)
            loss = (
                t.sum()
                if method == "empirical"
                else criterion(p, y)
                if method == "copula"
                else cecnn_loss(p, y, params["cecnn"])
                if method == "cecnn"
                else weight(p, y)
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            if method == "imtl":
                weight.backward_imtl(net, loss)
            else:
                loss.backward()
            norm = nn.utils.clip_grad_norm_(allparams, 5.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(y)
            base += float(t.sum().detach()) * len(y)
            n += len(y)
            if step == 0:
                print(
                    "FIRST_BATCH",
                    str(out),
                    ep,
                    "batch",
                    len(y),
                    "loss",
                    float(loss.detach()),
                    flush=True,
                )
        row = dict(
            epoch=ep,
            train_objective=total / n,
            train_empirical=base / n,
            seconds=time.time() - begin,
            grad_norm=float(norm),
        )
        if weight is not None:
            row.update(scale=weight.scale.detach().cpu().tolist(), **weight.last)
        history.append(row)
        write(out / "history.json", history)
        atomic(
            out / "last.pt",
            lambda h: torch.save(
                dict(
                    state_dict=trainable_state(net),
                    weighting=None if weight is None else weight.state_dict(),
                    optimizer=opt.state_dict(),
                    epoch=ep,
                    history=history,
                ),
                h,
            ),
        )
        print("EPOCH", str(out), row, flush=True)
    atomic(
        out / "final.pt",
        lambda h: torch.save(
            dict(
                state_dict=trainable_state(net),
                epoch=epochs,
                selection="final fixed epoch",
                weighting=None if weight is None else weight.state_dict(),
            ),
            h,
        ),
    )
    write(out / "finished.json", dict(epochs=epochs, selection="final fixed epoch; no validation"))


def fold_run(m, seed, fold, controls=False):
    root = ROOT / f"seed{seed}" / f"fold{fold}"
    root.mkdir(parents=True, exist_ok=True)
    split = m["splits"][str(seed)][fold]
    rows = m["cohort"]
    raw = np.array([[np.nan if a is None else a for a in r["vcdr"]] for r in rows])
    mean = np.nanmean(raw[split["train"]], axis=0)
    sd = np.nanstd(raw[split["train"]], axis=0)
    write(
        root / "preprocessing.json",
        dict(vCDR_mean=mean, vCDR_sd=sd, train_indices=split["train"], test_indices=split["test"]),
    )
    dl = batches(rows, split["train"], mean, sd, seed, True)
    edl = batches(rows, split["train"], mean, sd, seed)
    test = batches(rows, split["test"], mean, sd, seed)
    seed_all(seed * 100 + fold)
    net = Model().cuda()
    with torch.no_grad():
        nn.init.normal_(net.fc_regression.weight, std=0.0001)
        net.fc_regression.bias.zero_()
        nn.init.normal_(net.fc_classification.weight, std=0.0001)
        prior = np.array([rows[i]["glaucoma"] for i in split["train"]]).mean()
        net.fc_classification.bias.fill_(float(np.log(prior / (1 - prior))))
    if not controls:
        fit(net, dl, root / "empirical", "empirical")
    else:
        load_trainable(
            net, torch.load(root / "empirical/final.pt", weights_only=True)["state_dict"]
        )
    initial = trainable_state(net)
    if not (root / "parameters.json").exists():
        if controls:
            return False
        params = estimate_params(net, edl, root)
    else:
        params = json.load(open(root / "parameters.json"))
    for method in ["uncertainty", "imtl", "cecnn"] if controls else ["empirical", "copula"]:
        out = root / method
        if (out / "metrics.json").exists():
            continue
        load_trainable(net, initial)
        if method != "empirical":
            fit(net, dl, out, method, params)
        (p_train, y_train) = predict(net, edl)
        scores = p_train[:, 2:].numpy()
        if method == "copula":
            scores = report(p_train, y_train, mean, sd, params)[1]["decision_scores"]
        atomic(
            out / "training_scores.npz",
            lambda h: np.savez_compressed(h, scores=scores, labels=y_train[:, 2:].numpy()),
        )
        (p, y) = predict(net, test)
        (mm, extra) = report(p, y, mean, sd, params if method == "copula" else None)
        atomic(
            out / "test_predictions.npz",
            lambda h: np.savez_compressed(
                h,
                outputs=p.numpy(),
                labels=y.numpy(),
                vCDR_mean=mean,
                vCDR_sd=sd,
                patient_ids=np.array([rows[i]["patient_id"] for i in split["test"]]),
                **extra,
            ),
        )
        write(out / "metrics.json", mm)
        print("RESULT", seed, fold, method, mm, flush=True)
    return True


def main():
    global DATA, ROOT, WEIGHTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/papila"))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--folds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    args = parser.parse_args()
    (DATA, ROOT, WEIGHTS) = (args.data, args.output, args.weights)
    torch.set_num_threads(4)
    m = json.loads((ROOT / "manifest.json").read_text())
    for seed in args.seeds or m["seeds"]:
        for fold in args.folds:
            fold_run(m, seed, fold)
            fold_run(m, seed, fold, True)


if __name__ == "__main__":
    main()
