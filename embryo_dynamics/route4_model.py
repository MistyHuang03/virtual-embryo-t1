"""DB-BiFM in isotropically scaled frozen coordinates. Fitting takes coordinates only."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
import torch
from torch import nn
from torch.nn import functional as F


class Velocity(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.skip = nn.Linear(d + 1, d, bias=False)
        self.hidden = nn.Linear(d + 1, 64)
        self.out = nn.Linear(64, d)
        nn.init.zeros_(self.skip.weight)

    def forward(self, z, t):
        x = torch.cat((z, torch.ones_like(z[:, :1]) * (2 * t - 1)), dim=1)
        return self.skip(x) + self.out(self.hidden(x).tanh())

    @torch.no_grad()
    def constrain(self):
        for layer, cap in ((self.skip, 1.), (self.hidden, 1.5), (self.out, 1.5)):
            sigma = torch.linalg.svdvals(layer.weight.double())[0]
            layer.weight.div_((sigma / cap).clamp_min(1.).to(layer.weight))


class BoundedRate(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 1, 32), nn.Tanh(), nn.Linear(32, 1), nn.Tanh())

    def forward(self, z, t):
        x = torch.cat((z, torch.full_like(z[:, :1], 2 * t - 1)), dim=1)
        return 0.5 * self.net(x).flatten()


def integrate(field, z, rate=None):
    logmass = torch.zeros_like(z[:, 0])
    for step in range(4):
        t = step / 4
        if rate is not None:
            logmass = logmass + .25 * rate(z, t)
        z = z + .25 * field(z, t)
    return z, logmass


class Flow(nn.Module):
    def __init__(self, center, scale, growth=False):
        super().__init__()
        self.register_buffer('center', center)
        self.register_buffer('scale', scale)
        self.forward_field = Velocity(len(center))
        self.reverse_field = Velocity(len(center))
        self.rate = BoundedRate(len(center)) if growth else None

    def work(self, raw):
        return (raw.float() - self.center) / self.scale

    @torch.no_grad()
    def forecast(self, raw):
        end, logmass = integrate(self.forward_field, self.work(raw), self.rate)
        return (end * self.scale + self.center).double(), logmass.double().softmax(0), logmass.double()


def geometry(stages):
    x, y = [z.double() for z in stages]
    center = (x.mean(0) + y.mean(0)) / 2
    scale = (((x-center).square().mean() + (y-center).square().mean()) / 2).sqrt().clamp_min(1e-6)
    return center.float(), scale.float()


def radii(z):
    a = z.numpy()
    return cKDTree(a).query(a, k=[17], workers=1)[0].ravel()


def density_prob(r, alpha, dim):
    log_ratio = np.log(np.maximum(r, 1e-6) / max(np.median(r), 1e-6))
    w = np.exp(np.clip(dim * alpha * log_ratio, -np.log(2.), np.log(2.)))
    return w / w.sum()


def minibatch_plans(work, radius, alpha, seed, updates=700, size=256):
    rng = np.random.default_rng(seed)
    x, y = [z.numpy() for z in work]
    px, py = [density_prob(r, alpha, x.shape[1]) for r in radius]
    plans = np.empty((updates, 2, size), dtype=np.int64)
    for a, b in plans:
        a[:] = rng.choice(len(x), size, p=px)
        j = rng.choice(len(y), size, p=py)
        _, order = linear_sum_assignment(cdist(x[a], y[j], metric='sqeuclidean'))
        b[:] = j[order]
    return torch.from_numpy(plans)


def objective(model, x, y, t, point):
    delta = y - x
    q = x + t * delta
    vf, vr = model.forward_field, model.reverse_field
    f, r = vf(q, t), vr(q, 1 - t)
    fm = (F.mse_loss(f, delta) + F.mse_loss(r, -delta)) / 2
    kinetic = (f.square().mean() + r.square().mean()) / 2
    ox, oy = x[:64], y[:64]
    xx = integrate(vr, integrate(vf, ox)[0])[0]
    yy = integrate(vf, integrate(vr, oy)[0])[0]
    cycle = (F.mse_loss(xx, ox) + F.mse_loss(yy, oy)) / 2
    loss = fm + point['cycle'] * cycle + point['kinetic'] * kinetic
    return loss, (fm, cycle, kinetic)


def fit_motion(center, scale, work, plans, point, seed):
    torch.manual_seed(seed)
    model = Flow(center, scale)
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    generator = torch.Generator().manual_seed(seed)
    model.forward_field.constrain()
    model.reverse_field.constrain()
    history = []
    for a, b in plans:
        t = torch.rand(len(a), 1, generator=generator)
        loss, terms = objective(model, work[0][a], work[1][b], t, point)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        model.forward_field.constrain()
        model.reverse_field.constrain()
        history.append([float(v.detach()) for v in (loss, *terms)])
    return model, history


def growth_target(end, y):
    """Semi-relaxed OT, entropy relative to the product of empirical marginals."""
    cost = cdist(end.numpy(), y.numpy(), metric='sqeuclidean') / end.shape[1]
    kernel = -cost / .15
    a, b = -np.log(len(end)), -np.log(len(y))
    # pi_ij = a_i b_j exp(logu_i + logK_ij + logv_j).
    logv = np.zeros(len(y))
    for _ in range(48):
        logu = -logsumexp(kernel + logv[None, :] + b, axis=1) / 1.15
        logv = -logsumexp(kernel + logu[:, None] + a, axis=0)
    ratio = logu + logsumexp(kernel + logv[None, :] + b, axis=1)
    return torch.from_numpy(np.clip(ratio, -.5, .5)).float()


def fit_growth(model, work, seed):
    model.requires_grad_(False)
    torch.manual_seed(seed + 1000)
    model.rate = BoundedRate(len(model.center))
    optimizer = torch.optim.Adam(model.rate.parameters(), lr=.003)
    rng = np.random.default_rng(seed + 1000)
    history = []
    for _ in range(40):
        x, y = [z[rng.integers(len(z), size=256)] for z in work]
        end, logmass = integrate(model.forward_field, x, model.rate)
        target = growth_target(end.detach(), y)
        loss = F.mse_loss(logmass, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return history
