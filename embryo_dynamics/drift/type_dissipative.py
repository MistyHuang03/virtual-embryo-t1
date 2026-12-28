"""Centroid-local dissipative branches with a frozen soft type readout."""

import torch
from torch import nn
from .base import TypedMotion
from .unbalanced_ot import prototypes, product_sinkhorn


class TypeDissipative(TypedMotion):
    def __init__(self, dim, n_types, hidden, kappa, residual=False, *, proxy_mode='nearest_shared',
                 prototype_count=512, uot_epsilon=6., uot_tau=5., uot_init_seed=17, uot_eta_new=.25,
                 freeze_dissipative_factor: bool = False):
        super().__init__(dim, n_types, hidden)
        self.kappa = kappa
        self.proxy_mode = proxy_mode
        self.prototype_count = prototype_count
        self.uot_epsilon = uot_epsilon
        self.uot_tau = uot_tau
        self.uot_init_seed = uot_init_seed
        self.uot_eta_new = uot_eta_new
        self.velocity = nn.Parameter(torch.zeros(n_types, dim))
        self.skew = nn.Parameter(torch.zeros(dim, dim))
        self.freeze_dissipative_factor = freeze_dissipative_factor
        factor = torch.zeros(dim, dim) if freeze_dissipative_factor else 0.01 * torch.eye(dim)
        self.factor = nn.Parameter(factor, requires_grad=not freeze_dissipative_factor)
        self.register_buffer('centers', torch.zeros(n_types, dim))
        self.register_buffer('proxy', torch.zeros(n_types, dim))
        self.register_buffer('new_type', torch.zeros(n_types, dtype=torch.bool))
        self.register_buffer('neighbor', torch.full((n_types,), -1, dtype=torch.long))
        self.residual = None
        if residual:
            self.residual = nn.Sequential(
                nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, dim), nn.Tanh()
            )
            nn.init.zeros_(self.residual[-2].weight)
            nn.init.zeros_(self.residual[-2].bias)

    @torch.no_grad()
    def fit_types(self, x, y, wx, wy, kx, ky, raw_scale):
        k = len(self.centers)
        means, masses = [], []
        for u, w, labels in ((x, wx, kx), (y, wy, ky)):
            m = torch.bincount(labels, weights=w, minlength=k)
            means.append(
                torch.zeros_like(self.centers).index_add_(0, labels, u * w[:, None])
                / m[:, None].clamp_min(torch.finfo(u.dtype).tiny)
            )
            masses.append(m)
        a, b = masses
        m0, m1 = means
        self.centers.copy_((m0 * a[:, None] + m1 * b[:, None]) / (a + b)[:, None].clamp_min(1.0e-30))
        shared = torch.where((a > 0) & (b > 0))[0]
        self.new_type.copy_((a == 0) & (b > 0))
        self.velocity.zero_()
        self.velocity[shared] = m1[shared] - m0[shared]
        need_proxy = self.new_type
        if self.proxy_mode == 'uot_progenitor':
            need_proxy = self._initialize_uot(x, y, wx, wy, kx, ky, (a > 0) & (b == 0))
        if need_proxy.any():
            if not len(shared):
                raise ValueError('New-type proxy needs a positive-mass shared type')
            # Raw Euclidean and isotropically scaled Euclidean have identical nearest neighbours.
            target_centers = m1 if raw_scale is None else m1 * raw_scale
            closest = shared[torch.cdist(target_centers[need_proxy], target_centers[shared]).argmin(1)]
            self.neighbor[need_proxy] = closest
            self.proxy[need_proxy] = 0.5 * self.velocity[closest]
            self.velocity[need_proxy] = self.proxy[need_proxy]

    def _initialize_uot(self, x, y, wx, wy, kx, ky, disappearing):
        c0, a0, l0 = prototypes(x, wx, kx, self.prototype_count, self.uot_init_seed)
        c1, a1, l1 = prototypes(y, wy, ky, self.prototype_count, self.uot_init_seed)
        cost = torch.cdist(c0.double(), c1.double()).square().numpy()
        _, _, p, q, _ = product_sinkhorn(cost, a0.numpy(), a1.numpy(), self.uot_epsilon, self.uot_tau)
        backward = x.new_tensor(q)
        depart = x.new_tensor(p) @ c1 - c0
        arrive = c1 - backward.T @ c0
        missing = self.new_type.clone()
        for k in torch.where(self.new_type)[0]:
            mask = l1 == k
            mass = a1[mask].sum()
            if mass > 0:
                weights = a1[mask] / mass
                self.proxy[k] = self.uot_eta_new * (weights @ arrive[mask])
                self.velocity[k] = self.proxy[k]
                origin = torch.bincount(l0, weights=backward[:, mask] @ weights, minlength=len(missing))
                self.neighbor[k] = origin.argmax()
                missing[k] = False
        for k in torch.where(disappearing)[0]:
            mask = l0 == k
            mass = a0[mask].sum()
            if mass > 0:
                self.velocity[k] = (a0[mask] / mass) @ depart[mask]
        return missing

    def matrix(self):
        matrix = self.skew - self.skew.T
        if not self.freeze_dissipative_factor:
            matrix = matrix - self.factor @ self.factor.T
        identity = torch.eye(self.skew.shape[0], dtype=self.skew.dtype, device=self.skew.device)
        return matrix - self.kappa * identity

    def forward(self, u, q=None):
        q = self.type_probs(u) if q is None else q
        value = q @ self.velocity + (u - q @ self.centers) @ self.matrix().T
        return value if self.residual is None else value + self.residual(u)

    def proxy_penalty(self):
        diff = (self.velocity - self.proxy)[self.new_type]
        return diff.square().sum(1).mean() if len(diff) else self.velocity.new_zeros(())
