"""Sample construction (history window -> multi-horizon) and chronological splits."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Scaler":
        mean = np.nanmean(x, axis=0)
        std = np.nanstd(x, axis=0)
        std[std < 1e-8] = 1.0
        return cls(mean, std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse(self, x: np.ndarray, idx: np.ndarray | list[int]) -> np.ndarray:
        return x * self.std[idx] + self.mean[idx]


def chronological_split(n: int, ratios: list[float]) -> list[slice]:
    """Split the indices 0..n into consecutive pieces by ratio (training, validation, calibration, test)."""
    assert abs(sum(ratios) - 1.0) < 1e-6
    bounds = np.cumsum([0] + [int(round(r * n)) for r in ratios])
    bounds[-1] = n
    return [slice(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]


class MultiHorizonDataset(Dataset):
    """Samples from one or more time-series segments.

    features: list of arrays (T_i, M), already normalised (model input)
    targets:  list of arrays (T_i, K), QoS values on the normalised scale (regression target)
    labels:   list of arrays (T_i, K), violation labels (0/1/NaN)
    Each sample: x = features[t-L+1 : t+1], y = targets[t+h], v = labels[t+h] for each h.
    Windows never cross a segment boundary.
"""

    def __init__(self, features, targets, labels, lookback: int, horizons: list[int]):
        self.lookback = lookback
        self.horizons = np.asarray(horizons)
        self.features, self.targets, self.labels = features, targets, labels
        self.index = []
        hmax = int(self.horizons.max())
        for s, f in enumerate(features):
            for t in range(lookback - 1, len(f) - hmax):
                v = labels[s][t + self.horizons]
                y = targets[s][t + self.horizons]
                if np.isnan(f[t - lookback + 1 : t + 1]).any() or np.isnan(y).any() or np.isnan(v).any():
                    continue
                self.index.append((s, t))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i):
        s, t = self.index[i]
        x = self.features[s][t - self.lookback + 1 : t + 1]
        y = self.targets[s][t + self.horizons]  # (H, K)
        v = self.labels[s][t + self.horizons]   # (H, K)
        return (
            torch.as_tensor(x, dtype=torch.float32),
            torch.as_tensor(y, dtype=torch.float32),
            torch.as_tensor(v, dtype=torch.float32),
        )
