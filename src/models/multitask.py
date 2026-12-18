"""SLA-aware multi-task model: backbone + quantile head + violation head, and its loss."""
from __future__ import annotations

import torch
from torch import nn

from .backbones import BACKBONES


class SLAMultiTask(nn.Module):
    """Output per horizon h and QoS target k:
    q: (B, H, K, Q) QoS quantiles (normalised scale)
    logit: (B, H, K) logit of the SLA violation probability
"""

    def __init__(self, n_features: int, n_targets: int, horizons: list[int], quantiles: list[float],
                 backbone: str = "lstm", d_model: int = 64, n_layers: int = 2, dropout: float = 0.1,
                 lookback: int = 60):
        super().__init__()
        self.H, self.K, self.Q = len(horizons), n_targets, len(quantiles)
        self.register_buffer("quantiles", torch.tensor(quantiles, dtype=torch.float32))
        self.backbone = BACKBONES[backbone](n_features=n_features, d_model=d_model, n_layers=n_layers,
                                            dropout=dropout, lookback=lookback)
        d = self.backbone.out_dim
        self.reg_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, self.H * self.K * self.Q))
        self.cls_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, self.H * self.K))

    def forward(self, x, last=None):
        """last: (B, K) last observed target values (normalised scale). When given, the regression
        head predicts the difference from that value, so the model starts from persistence."""
        z = self.backbone(x)
        q = self.reg_head(z).view(-1, self.H, self.K, self.Q)
        if last is not None:
            q = q + last[:, None, :, None]
        q, _ = torch.sort(q, dim=-1)  # prevent quantile crossing
        logit = self.cls_head(z).view(-1, self.H, self.K)
        return q, logit


class DLinearMultiTask(nn.Module):
    """DLinear (Zeng et al., AAAI 2023) for quantiles: trend (moving average 25) + remainder, one linear layer each,
    directly from the target history. The initial weights are zero, so with `last` it starts from persistence. Onset score =
    a linear layer over all features of the window."""

    def __init__(self, n_features, horizons, quantiles, lookback=60, kernel=25):
        super().__init__()
        self.H, self.Q, self.k = len(horizons), len(quantiles), kernel
        self.trend, self.season = nn.Linear(lookback, self.H * self.Q), nn.Linear(lookback, self.H * self.Q)
        self.cls = nn.Linear(lookback * n_features, self.H)
        for m in (self.trend, self.season, self.cls):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x, last=None):
        y = x[:, :, 0]
        p = nn.functional.pad(y[:, None], (self.k // 2, self.k // 2), mode="replicate")
        tr = nn.functional.avg_pool1d(p, self.k, 1)[:, 0]
        q = (self.trend(tr) + self.season(y - tr)).view(-1, self.H, 1, self.Q)
        if last is not None:
            q = q + last[:, None, :, None]
        return torch.sort(q, dim=-1)[0], self.cls(x.flatten(1)).view(-1, self.H, 1)


def pinball_loss(q, y, quantiles):
    """q: (B,H,K,Q), y: (B,H,K)."""
    diff = y.unsqueeze(-1) - q
    return torch.maximum(quantiles * diff, (quantiles - 1) * diff).mean(dim=(0, 3))  # (H, K)


def focal_loss(logit, v, gamma: float = 2.0, alpha: float | None = None):
    p = torch.sigmoid(logit)
    ce = nn.functional.binary_cross_entropy_with_logits(logit, v, reduction="none")
    pt = v * p + (1 - v) * (1 - p)
    loss = ce * (1 - pt) ** gamma
    if alpha is not None:
        loss = loss * (v * alpha + (1 - v) * (1 - alpha))
    return loss.mean(0)  # (H, K)


def consistency_loss(q_median, logit, tau_norm, sign, temperature: float = 0.5):
    """Consistency term: the violation probability must agree with the position of the median relative to the threshold.

    margin = sign * (median - tau): positive means that the median is already past the threshold.
    sign = +1 for 'above' (delay), -1 for 'below' (throughput).
"""
    margin = sign * (q_median - tau_norm)
    target = torch.sigmoid(margin / temperature).detach()
    return ((torch.sigmoid(logit) - target) ** 2).mean(0)  # (H, K)


class SLALoss(nn.Module):
    def __init__(self, quantiles, tau_norm, sign, lambda_cls=1.0, mu_cons=0.1, focal_gamma=2.0,
                 horizon_weights=None):
        super().__init__()
        self.register_buffer("quantiles", torch.tensor(quantiles, dtype=torch.float32))
        self.register_buffer("tau", torch.tensor(tau_norm, dtype=torch.float32))   # (K,)
        self.register_buffer("sign", torch.tensor(sign, dtype=torch.float32))      # (K,)
        self.lambda_cls, self.mu_cons, self.gamma = lambda_cls, mu_cons, focal_gamma
        self.mid = int(torch.argmin((self.quantiles - 0.5).abs()))
        self.hw = None if horizon_weights is None else torch.tensor(horizon_weights, dtype=torch.float32)

    def forward(self, q, logit, y, v):
        l_reg = pinball_loss(q, y, self.quantiles)
        l_cls = focal_loss(logit, v, self.gamma)
        l_con = consistency_loss(q[..., self.mid], logit, self.tau, self.sign)
        per_h = l_reg + self.lambda_cls * l_cls + self.mu_cons * l_con  # (H, K)
        if self.hw is not None:
            per_h = per_h * self.hw.to(per_h.device).unsqueeze(-1)
        return per_h.mean(), {"reg": l_reg.mean().item(), "cls": l_cls.mean().item(),
                              "cons": l_con.mean().item()}
