"""Batched SPD solves shared by the DRO solver and the Sinkhorn-Newton refinement."""

from __future__ import annotations

import torch


def solve_spd(H: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Solve H x = g for a batch of SPD matrices H (B, d, d); H is treated as a constant,
    g (B, d) may carry gradients.

    H is symmetrically Jacobi-scaled first (barrier and transport Hessians are badly
    scaled); in the scaled matrix, which has a unit diagonal, a Cholesky failure can only
    come from rounding, and a tiny diagonal shift repairs it.
    """
    d = torch.diagonal(H, dim1=-2, dim2=-1).clamp_min(torch.finfo(H.dtype).tiny).rsqrt()
    Hs = H * d[:, :, None] * d[:, None, :]
    L, info = torch.linalg.cholesky_ex(Hs)
    eye = torch.eye(H.shape[-1], dtype=H.dtype, device=H.device)
    for shift in (1e-14, 1e-12, 1e-10, 1e-8):
        bad = info > 0
        if not bad.any():
            break
        Lb, ib = torch.linalg.cholesky_ex(Hs[bad] + shift * eye)
        L = L.clone()
        L[bad], info = Lb, info.masked_scatter(bad, ib)
    return torch.cholesky_solve((g * d).unsqueeze(-1), L).squeeze(-1) * d
