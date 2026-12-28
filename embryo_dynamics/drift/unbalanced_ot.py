"""Prototype transport, relative marginal growth and damped single-origin extrapolation."""

from math import expm1, isinf
import warnings

import numpy as np
import torch

from ..contracts import ParticleState
from .base import TypedMotion


def effective_time(dt, gamma):
    return dt if gamma == 0 else -expm1(-gamma * dt) / gamma


def decay_rate(alpha):
    from scipy.optimize import brentq

    if not 0 < alpha <= 1:
        raise ValueError('One-day effective time must be in (0,1]')
    return 0.0 if alpha == 1 else brentq(lambda g: effective_time(1.0, g) - alpha, 0.0, 1.0 / alpha)


def product_sinkhorn(cost, a, b, epsilon, tau, tolerance=1.0e-6, max_iter=10000):
    """Solve against a⊗b. Return both conditional kernels without dividing by small marginals."""
    from scipy.special import logsumexp, softmax

    cost, a, b = [np.asarray(v, dtype=np.float64) for v in (cost, a, b)]
    if (
        cost.shape != (a.size, b.size)
        or a.ndim != 1
        or b.ndim != 1
        or min(a.size, b.size) == 0
        or not np.isfinite(cost).all()
        or not (np.isfinite(a).all() and np.isfinite(b).all())
        or min(a.min(), b.min()) <= 0
        or not np.isclose(a.sum(), 1)
        or not np.isclose(b.sum(), 1)
        or not np.isfinite(epsilon)
        or epsilon <= 0
        or not tau > 0
    ):
        raise ValueError('Expected normalized positive prototype masses and a finite cost')
    loga, logb = np.log(a), np.log(b)
    factor = 1.0 if isinf(tau) else tau / (tau + epsilon)
    kernel = -cost / epsilon
    f, g = np.zeros_like(a), np.zeros_like(b)
    for it in range(max_iter):
        next_f = -factor * epsilon * logsumexp(kernel + (logb + g / epsilon)[None, :], axis=1)
        next_g = -factor * epsilon * logsumexp(kernel + (loga + next_f / epsilon)[:, None], axis=0)
        error = np.max(np.abs(f - next_f)) + np.max(np.abs(g - next_g))
        f, g = next_f, next_g
        if error < tolerance:
            break
    else:
        raise RuntimeError(f'Prototype Sinkhorn did not converge; residual {error}')
    forward = softmax(kernel + (logb + g / epsilon)[None, :], axis=1)
    backward = softmax(kernel + (loga + f / epsilon)[:, None], axis=0)
    return f, g, forward, backward, it + 1


def prototypes(u, weight, labels, budget, seed, *, return_assignment=False):
    """Allocate by type mass with a four-cell floor, then run weighted Lloyd within each type."""
    from sklearn.cluster import KMeans
    from sklearn.exceptions import ConvergenceWarning

    data, w, lab = [v.detach().cpu().numpy() for v in (u, weight, labels)]
    good = w > 0
    data, w, lab = data[good], w[good], lab[good]
    types, rev, sizes = np.unique(lab, return_inverse=True, return_counts=True)
    masses = np.bincount(rev, weights=w)
    counts = np.minimum(sizes, 4)
    budget = min(budget, len(w))
    if counts.sum() > budget:
        raise ValueError('Prototype budget too small for per-type minimum')
    # Divide the remaining seats proportionally after the floor, redistributing surplus from full types.
    while counts.sum() < budget:
        left = budget - counts.sum()
        available = sizes - counts
        eligible = np.flatnonzero(available > 0)
        quota = left * masses[eligible] / masses[eligible].sum()
        full = quota >= available[eligible]
        if full.any():
            counts[eligible[full]] = sizes[eligible[full]]
            continue
        base = np.floor(quota).astype(int)
        counts[eligible] += base
        order = np.argsort(-(quota - base), kind='stable')
        counts[eligible[order[: budget - counts.sum()]]] += 1
    centers, weights, kinds = [], [], []
    assignment = np.full(len(weight), -1, dtype=np.int64)
    input_rows = np.flatnonzero(good)
    for k, n in zip(types, counts):
        rows = lab == k
        x, mass = data[rows], w[rows]
        if n == len(x):
            z, m = x, mass
            local = np.arange(len(x))
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=ConvergenceWarning)
                km = KMeans(
                    n_clusters=int(n), n_init=1, max_iter=10, random_state=seed, algorithm='lloyd'
                ).fit(x, sample_weight=mass)
            group = km.labels_
            totals = np.bincount(group, weights=mass, minlength=n)
            sums = np.zeros((n, x.shape[1]), dtype=np.float64)
            np.add.at(sums, group, mass[:, None] * x)
            occupied = totals > 0
            m = totals[occupied]
            z = sums[occupied] / m[:, None]
            local = np.cumsum(occupied)[group] - 1
        assignment[input_rows[rows]] = len(kinds) + local
        centers.append(z)
        weights.append(m)
        kinds.extend([int(k)] * len(m))
    mass = np.concatenate(weights)
    result = u.new_tensor(np.vstack(centers)), u.new_tensor(mass / mass.sum()), labels.new_tensor(kinds)
    return (*result, assignment) if return_assignment else result


class PrototypeUOT(TypedMotion):
    def __init__(self, dim, n_types, hidden, cfg, sizes=None):
        super().__init__(dim, n_types, hidden)
        self.cfg = cfg
        self.gamma = decay_rate(cfg.uot_alpha)
        n, m = sizes or (0, 0)
        for t, size in enumerate((n, m)):
            for name in ('centers', 'displacement'):
                self.register_buffer(f'{name}{t}', torch.zeros(size, dim))
            for name in ('mass', 'rate', 'dual'):
                self.register_buffer(f'{name}{t}', torch.zeros(size))
            self.register_buffer(f'labels{t}', torch.zeros(size, dtype=torch.long))
        self.register_buffer('p_forward', torch.zeros(n, m))
        self.register_buffer('p_backward', torch.zeros(n, m))
        self.register_buffer('median_nn', torch.ones(()))
        self.register_buffer('limit', torch.zeros(()))

    @torch.no_grad()
    def fit_types(self, x, y, wx, wy, kx, ky, raw_scale):
        for t, (z, w, k) in enumerate(((x, wx, kx), (y, wy, ky))):
            c, m, labels = prototypes(z, w, k, self.cfg.prototype_count, self.cfg.seed)
            for name, v in [('centers', c), ('mass', m), ('labels', labels)]:
                setattr(self, f'{name}{t}', v)
        self.solve(self.cfg.uot_epsilon, self.cfg.uot_tau)

    @torch.no_grad()
    def solve(self, epsilon, tau):
        x, y = self.centers0, self.centers1
        cost = torch.cdist(x.double(), y.double()).square().numpy()
        f, g, p, q, _ = product_sinkhorn(cost, self.mass0.numpy(), self.mass1.numpy(), epsilon, tau)
        self.dual0, self.dual1, self.p_forward, self.p_backward = map(x.new_tensor, (f, g, p, q))
        self.displacement0 = self.p_forward @ y - x
        self.displacement1 = y - self.p_backward.T @ x
        new = ~torch.isin(self.labels1, self.labels0)
        self.displacement1[new] *= 0.25
        self.limit = torch.quantile(self.displacement1.norm(dim=1), 0.95)
        self.rate0 = self._bounded(
            (self.p_forward @ self.dual1 - self.dual0) / tau, ~torch.isin(self.labels0, self.labels1)
        )
        self.rate1 = self._bounded((self.dual1 - self.p_backward.T @ self.dual0) / tau, new)
        if len(y) > 1:
            distances = torch.cdist(y, y)
            distances.fill_diagonal_(torch.inf)
            self.median_nn = torch.quantile(distances.amin(1), 0.5).clamp_min(1.0e-6)

    @staticmethod
    def _bounded(raw, unique):
        return 0.4 * torch.tanh(torch.where(unique, 0.1, 0.5).to(raw) * raw / 0.4)

    def kernel_weights(self, u, forward=False, labels=None):
        centers, mass = (self.centers0, self.mass0) if forward else (self.centers1, self.mass1)
        h = self.median_nn * self.cfg.uot_bandwidth
        logits = mass.log() - torch.cdist(u, centers).square() / (2 * h.square())
        if self.cfg.uot_within_type_kernel:
            if (not isinstance(labels, torch.Tensor) or labels.shape != (len(u),)
                    or labels.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
                    or labels.device != u.device):
                raise ValueError('Within-type kernel requires one integer source label per query row')
            proto_labels = self.labels0 if forward else self.labels1
            matches = labels[:, None] == proto_labels
            logits = logits.masked_fill(matches.any(dim=1, keepdim=True) & ~matches, -torch.inf)
        return logits.softmax(1)

    def fields(self, u, forward=False, labels=None):
        displacement, rate = ((self.displacement0, self.rate0) if forward
                              else (self.displacement1, self.rate1))
        kernel = self.kernel_weights(u, forward, labels=labels)
        velocity = kernel @ displacement
        if not forward:
            velocity = velocity * (self.limit / velocity.norm(dim=1, keepdim=True).clamp_min(1.0e-8)).clamp(
                max=1.0
            )
        return velocity, kernel @ rate

    def forward(self, u, labels=None):
        return self.fields(u, labels=labels)[0]

    def jump(self, initial, t, mode, labels=None):
        if mode not in ('e85_to_e95_eval', 'extrapolate'):
            raise ValueError('Unknown prototype transport mode')
        forward = mode == 'e85_to_e95_eval'
        if forward and (initial.time != 0 or t != 1):
            raise ValueError('Forward evaluation requires E8.5 to E9.5')
        if not forward and initial.time != 1:
            raise ValueError('Extrapolation anchors at E9.5; for early validation select e85_to_e95_eval')
        if not (initial.log_weight == initial.log_weight[0]).all():
            raise ValueError(
                'Closed-form weights require equal source particles; use n_particles to resample'
            )
        h = 1.0 if forward else effective_time(t - initial.time, self.gamma)
        velocity, rate = self.fields(initial.z, forward, labels=labels)
        logw = initial.log_weight + h * rate if self.cfg.uot_growth else initial.log_weight
        return ParticleState(initial.z + h * velocity, logw, t)
