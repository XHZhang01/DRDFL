"""Conditional generative models P_theta(c | x) of Section 5.2: a conditional normalizing
flow (CNF) and a Gaussian mixture density network (GMDN).

Both expose
  log_prob(c, x):   c (N, S, n_c), x (N, n_x) -> (N, S) log densities in original units
  rsample(x, M):    (N, M, n_c) reparameterized particles c = T_theta(eps; x), so that
                    gradients reach theta through the particles (Section 4.1)

Internally both work in standardized coordinates, c_std = (c - c_mean) / c_scale and
x_std = (x - x_mean) / x_scale, with statistics fixed from the training data; the
change of variables adds -sum(log c_scale) to the log density.

CNF: base N(0, I); L affine coupling layers u_b <- u_b * exp(s) + t with
(s, t) = NN([u_a, e(x)]) and a soft-clamped log-scale s = k tanh(s_raw / k); a fixed
random permutation before each coupling; then a conditional elementwise affine map
c_std = m(x) + sigma(x) * u. Output layers are zero-initialized, so the untrained flow
is N(0, I) in standardized units, i.e. it matches the first two marginal moments.

GMDN: pi(x) = softmax, mu_k(x), and Cholesky factors L_k(x) with softplus diagonal.
Sampling draws the component labels without gradient and keeps them fixed
(Remark K.2); c = mu_k(x) + L_k(x) eps is reparameterized in mu and L.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

LOG_2PI = math.log(2 * math.pi)


class Standardizer(nn.Module):
    """Fixed affine standardization of x and c, fitted on training data."""

    def __init__(self, x_mean, x_scale, c_mean, c_scale):
        super().__init__()
        for name, v in dict(x_mean=x_mean, x_scale=x_scale, c_mean=c_mean, c_scale=c_scale).items():
            self.register_buffer(name, torch.as_tensor(v, dtype=torch.get_default_dtype()))

    @classmethod
    def fit(cls, x, c):
        """x (N, n_x), c (N, S, n_c) training arrays."""
        x = torch.as_tensor(x, dtype=torch.get_default_dtype())
        c = torch.as_tensor(c, dtype=torch.get_default_dtype()).reshape(-1, c.shape[-1])
        return cls(x.mean(0), x.std(0).clamp_min(1e-8), c.mean(0), c.std(0).clamp_min(1e-8))

    def x(self, x):
        return (x - self.x_mean) / self.x_scale

    def c_to_std(self, c):
        return (c - self.c_mean) / self.c_scale

    def c_from_std(self, c_std):
        return self.c_mean + self.c_scale * c_std

    def log_det_c(self):
        """log |d c_std / d c| = -sum(log c_scale)."""
        return -torch.log(self.c_scale).sum()


def _mlp(d_in, d_hidden, d_out, n_hidden, zero_last=False):
    layers, d = [], d_in
    for _ in range(n_hidden):
        layers += [nn.Linear(d, d_hidden), nn.SiLU()]
        d = d_hidden
    last = nn.Linear(d, d_out)
    if zero_last:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


class ConditionalModel(nn.Module):
    def __init__(self, standardizer: Standardizer):
        super().__init__()
        self.std = standardizer

    def log_prob(self, c, x):
        raise NotImplementedError

    def rsample(self, x, M):
        raise NotImplementedError

    def nll(self, c, x):
        """Mean negative log-likelihood per outcome, in standardized units (for monitoring and
        pretraining; differs from the original-units NLL by the constant sum(log c_scale))."""
        return -(self.log_prob(c, x) - self.std.log_det_c()).mean()


class _Coupling(nn.Module):
    def __init__(self, n_c, d_ctx, hidden, n_hidden, clamp):
        super().__init__()
        self.d_a = n_c // 2
        self.d_b = n_c - self.d_a
        self.clamp = clamp
        self.net = _mlp(self.d_a + d_ctx, hidden, 2 * self.d_b, n_hidden, zero_last=True)

    def _st(self, ua, ctx):
        h = self.net(torch.cat([ua, ctx], -1))
        s, t = h[..., : self.d_b], h[..., self.d_b:]
        return self.clamp * torch.tanh(s / self.clamp), t

    def forward(self, u, ctx):
        """base -> data direction; returns (v, log|det dv/du|)."""
        ua, ub = u[..., : self.d_a], u[..., self.d_a:]
        s, t = self._st(ua, ctx)
        return torch.cat([ua, ub * torch.exp(s) + t], -1), s.sum(-1)

    def inverse(self, v, ctx):
        """data -> base direction; returns (u, log|det du/dv|)."""
        va, vb = v[..., : self.d_a], v[..., self.d_a:]
        s, t = self._st(va, ctx)
        return torch.cat([va, (vb - t) * torch.exp(-s)], -1), -s.sum(-1)


class ConditionalRealNVP(ConditionalModel):
    def __init__(self, standardizer: Standardizer, n_x: int, n_c: int, n_layers: int = 6,
                 hidden: int = 128, n_hidden: int = 2, d_ctx: int = 32, clamp: float = 2.5,
                 perm_seed: int = 0):
        super().__init__(standardizer)
        self.n_c = n_c
        self.ctx = _mlp(n_x, hidden, d_ctx, 1)
        self.couplings = nn.ModuleList(_Coupling(n_c, d_ctx, hidden, n_hidden, clamp) for _ in range(n_layers))
        g = torch.Generator().manual_seed(perm_seed)
        perms = torch.stack([torch.randperm(n_c, generator=g) for _ in range(n_layers)])
        self.register_buffer("perms", perms)
        self.register_buffer("inv_perms", torch.argsort(perms, dim=-1))
        self.out = _mlp(d_ctx, hidden, 2 * n_c, 1, zero_last=True)   # final conditional affine
        self.clamp = clamp

    def _context(self, x):
        e = self.ctx(self.std.x(x))
        h = self.out(e)
        log_sigma = self.clamp * torch.tanh(h[..., self.n_c:] / self.clamp)
        return e, h[..., : self.n_c], log_sigma

    def _forward(self, eps, e, m, log_sigma):
        """eps (N, M, n_c) -> c_std, with log|det|."""
        u, logdet = eps, torch.zeros(eps.shape[:-1], dtype=eps.dtype, device=eps.device)
        e = e[:, None, :].expand(*eps.shape[:-1], e.shape[-1])
        for perm, layer in zip(self.perms, self.couplings):
            u, ld = layer(u[..., perm], e)
            logdet = logdet + ld
        c_std = m[:, None, :] + torch.exp(log_sigma)[:, None, :] * u
        return c_std, logdet + log_sigma.sum(-1)[:, None]

    def rsample(self, x, M, generator=None):
        e, m, log_sigma = self._context(x)
        eps = torch.randn(x.shape[0], M, self.n_c, dtype=x.dtype, device=x.device, generator=generator)
        c_std, _ = self._forward(eps, e, m, log_sigma)
        return self.std.c_from_std(c_std)

    def log_prob(self, c, x):
        e, m, log_sigma = self._context(x)
        u = (self.std.c_to_std(c) - m[:, None, :]) * torch.exp(-log_sigma)[:, None, :]
        logdet = -log_sigma.sum(-1)[:, None].expand(u.shape[:-1])
        e = e[:, None, :].expand(*u.shape[:-1], e.shape[-1])
        for perm, inv, layer in zip(reversed(self.perms), reversed(self.inv_perms), reversed(self.couplings)):
            u, ld = layer.inverse(u, e)
            u = u[..., inv]
            logdet = logdet + ld
        base = -0.5 * (u * u).sum(-1) - 0.5 * self.n_c * LOG_2PI
        return base + logdet + self.std.log_det_c()


class GMDN(ConditionalModel):
    def __init__(self, standardizer: Standardizer, n_x: int, n_c: int, n_comp: int = 3,
                 hidden: int = 128, n_hidden: int = 2, min_diag: float = 1e-3):
        super().__init__(standardizer)
        self.n_c, self.K, self.min_diag = n_c, n_comp, min_diag
        self.n_tril = n_c * (n_c + 1) // 2
        self.body = _mlp(n_x, hidden, hidden, n_hidden - 1)
        self.head_logit = nn.Linear(hidden, n_comp)
        self.head_mu = nn.Linear(hidden, n_comp * n_c)
        self.head_L = nn.Linear(hidden, n_comp * self.n_tril)
        rows, cols = torch.tril_indices(n_c, n_c)
        self.register_buffer("rows", rows)
        self.register_buffer("cols", cols)
        # start near N(0, I) per component, with spread-out means
        nn.init.zeros_(self.head_L.weight)
        with torch.no_grad():
            diag = rows == cols
            self.head_L.bias.zero_()
            self.head_L.bias.view(n_comp, self.n_tril)[:, diag] = math.log(math.e - 1)   # softplus^-1(1)
            self.head_mu.weight.mul_(0.1)

    def _params(self, x):
        h = F.silu(self.body(self.std.x(x)))
        N = x.shape[0]
        logits = self.head_logit(h)
        mu = self.head_mu(h).view(N, self.K, self.n_c)
        raw = self.head_L(h).view(N, self.K, self.n_tril)
        L = torch.zeros(N, self.K, self.n_c, self.n_c, dtype=x.dtype, device=x.device)
        diag = self.rows == self.cols
        vals = torch.where(diag, F.softplus(raw) + self.min_diag, raw)
        L[..., self.rows, self.cols] = vals
        return logits, mu, L

    def log_prob(self, c, x):
        logits, mu, L = self._params(x)
        c_std = self.std.c_to_std(c)                                   # (N, S, n_c)
        diff = c_std[:, :, None, :] - mu[:, None, :, :]                # (N, S, K, n_c)
        Lb = L[:, None].expand(-1, c.shape[1], -1, -1, -1)
        sol = torch.linalg.solve_triangular(Lb, diff.unsqueeze(-1), upper=False).squeeze(-1)
        logdet = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)  # (N, K)
        comp = -0.5 * (sol * sol).sum(-1) - logdet[:, None] - 0.5 * self.n_c * LOG_2PI
        lp = torch.logsumexp(F.log_softmax(logits, -1)[:, None, :] + comp, -1)
        return lp + self.std.log_det_c()

    def rsample(self, x, M, generator=None):
        logits, mu, L = self._params(x)
        N = x.shape[0]
        with torch.no_grad():
            k = torch.multinomial(F.softmax(logits, -1), M, replacement=True, generator=generator)  # fixed labels
        eps = torch.randn(N, M, self.n_c, dtype=x.dtype, device=x.device, generator=generator)
        idx = k[..., None]
        mu_k = torch.gather(mu, 1, idx.expand(-1, -1, self.n_c))
        L_k = torch.gather(L, 1, idx[..., None].expand(-1, -1, self.n_c, self.n_c))
        c_std = mu_k + (L_k @ eps.unsqueeze(-1)).squeeze(-1)
        return self.std.c_from_std(c_std)


def build_model(kind: str, standardizer: Standardizer, n_x: int, n_c: int, **kw) -> ConditionalModel:
    kind = kind.lower()
    if kind == "cnf":
        return ConditionalRealNVP(standardizer, n_x, n_c, **kw)
    if kind == "gmdn":
        return GMDN(standardizer, n_x, n_c, **kw)
    raise ValueError(f"unknown model kind {kind!r} (use 'cnf' or 'gmdn')")
