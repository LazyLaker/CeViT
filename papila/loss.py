# Compute the mixed Gaussian copula loss with two binary outcomes and a fixed correlation matrix.
import math
from typing import Union

import torch
from scipy.stats import multivariate_normal
from torch import Tensor, nn
from torch.nn import functional as F

LOG2 = math.log(2.0)
LOG2PI = math.log(2.0 * math.pi)


def _ndtri_logp(log_p: Tensor) -> Tensor:
    lower = log_p <= -LOG2
    upper_input = torch.where(lower, torch.full_like(log_p, -LOG2), log_p)
    small_log_p = torch.where(lower, log_p, torch.log(-torch.expm1(upper_input)))
    ordinary = torch.special.ndtri(torch.exp(small_log_p.clamp_min(-700.0)))
    asymptotic = -torch.sqrt(-2.0 * small_log_p)
    z = torch.where(small_log_p < -700.0, asymptotic, ordinary)
    for _ in range(5):
        log_cdf = torch.special.log_ndtr(z)
        slope = torch.exp(-0.5 * z.square() - 0.5 * LOG2PI - log_cdf)
        z = z - (log_cdf - small_log_p) / slope
    return torch.where(lower, z, -z)


def binary_threshold(logits: Tensor) -> Tensor:
    positive = logits >= 0
    lower_log_p = torch.where(positive, F.logsigmoid(-logits), F.logsigmoid(logits))
    z = _ndtri_logp(lower_log_p)
    return torch.where(positive, z, -z)


class BivariateCDF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, upper, cov):
        if cov.requires_grad:
            raise ValueError("Pass a fixed estimated correlation matrix.")
        ctx.save_for_backward(upper, cov)
        values = [
            multivariate_normal.cdf(z, cov=v, maxpts=1000000, abseps=1e-06, releps=1e-06)
            for (z, v) in zip(upper.detach().cpu().numpy(), cov.detach().cpu().numpy())
        ]
        return upper.new_tensor(values)

    @staticmethod
    def backward(ctx, grad):
        (upper, cov) = ctx.saved_tensors
        sd = cov.diagonal(dim1=-2, dim2=-1).sqrt()
        z = upper / sd
        rho = cov[:, 0, 1, None] / sd.prod(1, keepdim=True)
        conditional = (z.flip(1) - rho * z) / torch.sqrt(1 - rho.square())
        slopes = (
            torch.exp(-0.5 * z.square())
            / (math.sqrt(2 * math.pi) * sd)
            * torch.special.ndtr(conditional)
        )
        return (grad[:, None] * slopes, None)


class GaussianCopulaNLL(nn.Module):
    def __init__(self, n_continuous, n_binary, reduction="sum"):
        super().__init__()
        if n_binary != 2:
            raise ValueError("Two binary responses required")
        self.n_continuous = n_continuous
        self.n_binary = n_binary
        self.reduction = reduction
        self.validate_args = True

    def _log_orthant(self, upper, chol):
        probability = BivariateCDF.apply(upper, chol @ chol.transpose(-1, -2))
        if not ((probability > 0) & (probability <= 1)).all():
            raise FloatingPointError("Invalid Gaussian probability")
        return probability.log()

    def forward(
        self,
        mu: Tensor,
        logits: Tensor,
        y_cont: Tensor,
        y_binary: Tensor,
        gamma: Tensor,
        sigma: Union[Tensor, float] = 1.0,
        *,
        return_parts: bool = False,
    ):
        (p0, p1) = (self.n_continuous, self.n_binary)
        batch = mu.shape[0] if mu.ndim else 0
        if not batch:
            raise ValueError("A nonempty batch is required")
        for name, value, shape in [
            ("mu", mu, (batch, p0)),
            ("y_cont", y_cont, (batch, p0)),
            ("logits", logits, (batch, p1)),
            ("y_binary", y_binary, (batch, p1)),
            ("gamma", gamma, (p0 + p1, p0 + p1)),
        ]:
            if tuple(value.shape) != shape:
                raise ValueError(f"{name} shape {tuple(value.shape)} != {shape}")
            if value.device != mu.device:
                raise ValueError(f"{name} must be on the same device as mu")
        (mu, logits, yc, yb, g) = [
            x.to(torch.float64) for x in (mu, logits, y_cont, y_binary, gamma)
        ]
        scale = torch.as_tensor(sigma, dtype=torch.float64, device=mu.device)
        scale = torch.broadcast_to(scale, mu.shape)
        if self.validate_args:
            if not all((torch.isfinite(x).all() for x in (mu, logits, yc, yb, g, scale))):
                raise ValueError("Inputs must be finite; missing labels are not supported")
            if not torch.all((yb == 0) | (yb == 1)):
                raise ValueError("Binary labels must be 0 or 1")
            if not torch.all(scale > 0):
                raise ValueError("sigma must be strictly positive")
            if not torch.allclose(g, g.T, atol=1e-07, rtol=1e-07):
                raise ValueError("gamma must be symmetric")
            if not torch.allclose(
                g.diagonal(), torch.ones_like(g.diagonal()), atol=1e-06, rtol=1e-06
            ):
                raise ValueError("gamma must be a correlation matrix with unit diagonal")
        if p0:
            e = (yc - mu) / scale
            lc = torch.linalg.cholesky(g[:p0, :p0])
            whitened = torch.linalg.solve_triangular(lc, e.T, upper=False).T
            cont_nll = (
                0.5 * whitened.square().sum(-1)
                + lc.diagonal().log().sum()
                + scale.log().sum(-1)
                + 0.5 * p0 * LOG2PI
            )
            if p1:
                beta = torch.cholesky_solve(g[:p0, p0:], lc)
                conditional_mean = e @ beta
                conditional_covariance = g[p0:, p0:] - g[p0:, :p0] @ beta
        else:
            cont_nll = mu.new_zeros(batch)
            conditional_mean = mu.new_zeros(batch, p1)
            conditional_covariance = g
        if p1:
            lb = torch.linalg.cholesky(conditional_covariance)
            sign = 1.0 - 2.0 * yb
            threshold = binary_threshold(logits)
            upper = sign * (threshold - conditional_mean)
            signed_chol = sign[:, :, None] * lb[None, :, :] * sign[:, None, :]
            bin_nll = -self._log_orthant(upper, signed_chol)
        else:
            bin_nll = mu.new_zeros(batch)
        per_sample = cont_nll + bin_nll
        loss = (
            per_sample.mean()
            if self.reduction == "mean"
            else per_sample.sum()
            if self.reduction == "sum"
            else per_sample
        )
        if return_parts:
            return dict(
                loss=loss, nll_per_sample=per_sample, continuous_nll=cont_nll, binary_nll=bin_nll
            )
        return loss
