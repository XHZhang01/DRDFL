"""Dataset loading for DRDFL.

Expects an .npz file with arrays x_<split> (N, n_x) and c_<split> (N, S, n_c), e.g. the
output of ``synthetic_data.py``. Every sample i holds S observed outcomes C_i, whose
empirical measure is P*-hat_i in the nonconformity score and in the task loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Split:
    x: torch.Tensor          # (N, n_x)
    c: torch.Tensor          # (N, S, n_c)

    def __len__(self):
        return self.x.shape[0]

    def subset(self, idx):
        idx = torch.as_tensor(idx, dtype=torch.long)
        return Split(self.x[idx], self.c[idx])


def load_splits(path, names=("train", "val", "cal", "test"), optional=("cal_noshift", "test_noshift"),
                dtype=torch.float64) -> dict[str, Split]:
    out = {}
    with np.load(path, allow_pickle=False) as f:
        for name in tuple(names) + tuple(optional):
            if f"x_{name}" not in f.files:
                if name in names:
                    raise KeyError(f"{path} has no split {name!r}")
                continue
            x, c = f[f"x_{name}"], f[f"c_{name}"]
            if c.ndim != 3 or x.shape[0] != c.shape[0]:
                raise ValueError(f"split {name}: expected x (N, n_x) and c (N, S, n_c), got {x.shape}, {c.shape}")
            out[name] = Split(torch.as_tensor(x, dtype=dtype), torch.as_tensor(c, dtype=dtype))
    return out


def split_in_two(split: Split, seed: int) -> tuple[Split, Split]:
    """Random halves (used for D_val: one half calibrates the radius, the other evaluates)."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(split), generator=g)
    h = len(split) // 2
    return split.subset(perm[:h]), split.subset(perm[h:])
