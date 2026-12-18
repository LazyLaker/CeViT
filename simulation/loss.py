# Evaluate the differentiable four-response Gaussian copula loss for synthetic images.
import math

import numpy as np
import torch
import torch.nn as nn

(_GL_NODES, _GL_WEIGHTS) = np.polynomial.legendre.leggauss(64)
_SQRT2 = math.sqrt(2.0)
_TWO_PI = 2.0 * math.pi


def std_normal_cdf(x):
    return 0.5 * torch.erfc(-x / _SQRT2)


def std_normal_icdf(p):
    return _SQRT2 * torch.erfinv(2.0 * p - 1.0)


def bvn_cdf_torch(h, k, rho, nodes, weights):
    rho = torch.clamp(rho, -0.999, 0.999)
    t = 0.5 * rho.unsqueeze(-1) * (nodes + 1.0)
    w = 0.5 * rho.unsqueeze(-1) * weights
    one_m_t2 = 1.0 - t * t
    (hh, kk) = (h.unsqueeze(-1), k.unsqueeze(-1))
    quad = torch.exp(-(hh**2 - 2.0 * t * hh * kk + kk**2) / (2.0 * one_m_t2)) / torch.sqrt(one_m_t2)
    return std_normal_cdf(h) * std_normal_cdf(k) + (quad * w).sum(-1) / _TWO_PI


class parametricLoss(nn.Module):
    def __init__(self, prob_eps=1e-06, c_floor=1e-10):
        super(parametricLoss, self).__init__()
        self.prob_eps = prob_eps
        self.c_floor = c_floor

    def forward(self, y_hat, y, gamma12, gamma34, gamma3412, sigma1, sigma2):
        out_dtype = y_hat.dtype
        (dtype, device) = (torch.float64, y_hat.device)
        nodes = torch.as_tensor(_GL_NODES, dtype=dtype, device=device)
        weights = torch.as_tensor(_GL_WEIGHTS, dtype=dtype, device=device)
        g12 = gamma12.to(dtype)
        g3412 = gamma3412.to(dtype)
        g12_inv = torch.inverse(g12)
        V_tilde = gamma34.to(dtype) - g3412 @ g12_inv @ g3412.T
        (y3, y4) = (y[0].to(dtype), y[2].to(dtype))
        p3 = y_hat[0].to(dtype).clamp(self.prob_eps, 1.0 - self.prob_eps)
        p4 = y_hat[2].to(dtype).clamp(self.prob_eps, 1.0 - self.prob_eps)
        (a1, a2) = (-std_normal_icdf(p3), -std_normal_icdf(p4))
        resid = (y - y_hat).to(dtype)
        q = torch.stack([resid[1] / sigma1.to(dtype), resid[3] / sigma2.to(dtype)], dim=0)
        mu_tilde = g3412 @ (g12_inv @ q)
        sd = torch.sqrt(torch.diagonal(V_tilde).clamp_min(1e-12))
        rho = V_tilde[0, 1] / (sd[0] * sd[1])
        h = (a1 - mu_tilde[0]) / sd[0]
        k = (a2 - mu_tilde[1]) / sd[1]
        (s3, s4) = (2.0 * y3 - 1.0, 2.0 * y4 - 1.0)
        C = bvn_cdf_torch(-s3 * h, -s4 * k, (s3 * s4 * rho).expand_as(h), nodes, weights)
        C = C.clamp_min(self.c_floor)
        quad_form = (q * (g12_inv @ q)).sum(0)
        return (0.5 * quad_form - torch.log(C)).sum().to(out_dtype)
