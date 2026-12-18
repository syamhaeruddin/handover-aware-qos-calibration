"""Interchangeable encoder backbones. All take x (B, L, M) and return z (B, D)."""
from __future__ import annotations

import torch
from torch import nn


class LSTMBackbone(nn.Module):
    def __init__(self, n_features: int, d_model: int, n_layers: int, dropout: float, **_):
        super().__init__()
        self.rnn = nn.LSTM(n_features, d_model, n_layers, batch_first=True,
                           dropout=dropout if n_layers > 1 else 0.0)
        self.out_dim = d_model

    def forward(self, x):
        h, _ = self.rnn(x)
        return h[:, -1]


class _CausalConv(nn.Module):
    def __init__(self, c_in, c_out, k, dilation, dropout):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=dilation)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):  # (B, C, L)
        y = self.conv(nn.functional.pad(x, (self.pad, 0)))
        return self.drop(self.act(y)) + self.res(x)


class TCNBackbone(nn.Module):
    def __init__(self, n_features: int, d_model: int, n_layers: int, dropout: float, kernel: int = 3, **_):
        super().__init__()
        layers, c = [], n_features
        for i in range(max(n_layers, 1) * 2):
            layers.append(_CausalConv(c, d_model, kernel, 2 ** i, dropout))
            c = d_model
        self.net = nn.Sequential(*layers)
        self.out_dim = d_model

    def forward(self, x):
        return self.net(x.transpose(1, 2))[:, :, -1]


class PatchTSTBackbone(nn.Module):
    """Compact PatchTST (Nie et al., ICLR 2023): patches + Transformer encoder.

    Note: the original PatchTST is channel-independent; this version projects all channels of a patch
    together so that the radio covariates are used. For the original PatchTST baseline
    use the neuralforecast / Time-Series-Library implementation.
"""

    def __init__(self, n_features: int, d_model: int, n_layers: int, dropout: float,
                 lookback: int = 60, patch_len: int = 8, stride: int = 4, n_heads: int = 4, **_):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        n_patches = (lookback - patch_len) // stride + 1
        self.proj = nn.Linear(patch_len * n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_patches, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out_dim = d_model

    def forward(self, x):  # (B, L, M)
        p = x.unfold(1, self.patch_len, self.stride)        # (B, N, M, P)
        p = p.flatten(2)                                     # (B, N, M*P)
        z = self.enc(self.proj(p) + self.pos[:, : p.shape[1]])
        return z.mean(1)


class ITransformerBackbone(nn.Module):
    """Compact iTransformer (Liu et al., ICLR 2024): each variable (a series of length L) becomes one token."""

    def __init__(self, n_features: int, d_model: int, n_layers: int, dropout: float, lookback: int = 60,
                 n_heads: int = 4, **_):
        super().__init__()
        self.embed = nn.Linear(lookback, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out_dim = 2 * d_model

    def forward(self, x):  # (B, L, M); variable token 0 = target
        z = self.enc(self.embed(x.transpose(1, 2)))
        return torch.cat([z[:, 0], z.mean(1)], -1)


BACKBONES = {"lstm": LSTMBackbone, "tcn": TCNBackbone, "patchtst": PatchTSTBackbone,
             "itransformer": ITransformerBackbone}
