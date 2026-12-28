"""One-day raw-coordinate empirical Bayes correction of a frozen 3B branch."""
from dataclasses import dataclass, replace

import numpy as np
import torch

from .predict import predict


@dataclass(frozen=True)
class Calibration:
    labels: tuple
    delta: np.ndarray
    r0: np.ndarray
    alpha: float

    @classmethod
    def from_stats(cls, s):
        return cls(tuple(s['labels']), np.asarray(s['delta']), np.asarray(s['r0']), s['alpha'])

    def apply(self, z, labels, gamma):
        if gamma not in (0., .5, 1.):
            raise ValueError('Unregistered gamma')
        z, labels = np.asarray(z), np.asarray(labels)
        if z.ndim != 2 or z.shape[1:] != self.r0.shape or labels.shape != (len(z),):
            raise ValueError('Expected aligned particles and source labels in raw coordinates')
        if gamma == 0:
            return z.copy()
        deltas = dict(zip(self.labels, self.delta))
        out = np.empty_like(z)
        for label in np.unique(labels):
            mask = labels == label
            group = z[mask]
            center = group.mean(0)
            # Algebraically identical to center + shift + alpha**gamma * (group-center).
            # The increment form preserves a zero correction bit for bit.
            out[mask] = group + (gamma*deltas.get(label, self.r0)
                                 + (self.alpha**gamma - 1.)*(group-center))
        return out


def statistics(predicted, types0, observed, types1):
    """Unweighted class statistics on train particles, calculated in float64."""
    x, y = (np.asarray(z, dtype=np.float64) for z in (predicted, observed))
    a, b = map(np.asarray, (types0, types1))
    if (x.ndim != 2 or y.ndim != 2 or not x.shape[1] or x.shape[1] != y.shape[1]
            or a.shape != (len(x),) or b.shape != (len(y),)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Incompatible training arrays')
    labels = np.union1d(a, b)
    k, d = len(labels), x.shape[1]
    m, n = np.zeros(k, int), np.zeros(k, int)
    mx, my = np.zeros((k, d)), np.zeros((k, d))
    p, q = np.zeros(k), np.zeros(k)
    for i, label in enumerate(labels):
        for z, t, count, mean, var in ((x, a, m, mx, p), (y, b, n, my, q)):
            v = z[t == label]
            count[i] = len(v)
            if len(v):
                mean[i] = v.mean(0)
            if len(v) >= 2:
                var[i] = np.square(v - mean[i]).sum() / (d*(len(v)-1))
    valid = (m >= 2) & (n >= 2)
    if not valid.any():
        raise ValueError('The pooled drift is unidentified without a shared eligible class')
    e = np.where(valid, m*n/(m+n), 0.)
    r = my - mx
    total = e.sum()
    r0 = e @ r / total
    sigma = (((m-1)*p + (n-1)*q)[valid]).sum() / (m+n-2)[valid].sum()
    tau = 0.
    if valid.sum() > 1:
        tau = max(0., (e @ np.square(r-r0).sum(axis=1)/d - (valid.sum()-1)*sigma)
                  / (total - e@e/total))
    w = np.divide(e*tau, e*tau+sigma, out=np.zeros(k), where=e*tau+sigma > 0)
    delta = r0 + w[:, None]*(r-r0)
    p_sum, q_sum = e@p, e@q
    scale = np.sqrt(q_sum/p_sum) if p_sum > 0 else (1. if q_sum == 0 else np.inf)
    return dict(labels=labels.tolist(), m=m.tolist(), n=n.tolist(), mean_pred=mx.tolist(),
                mean_target=my.tolist(), p=p.tolist(), q=q.tolist(), C_plus=labels[valid].tolist(),
                e=e.tolist(), r0=r0.tolist(), sigma2=float(sigma), tau2=float(tau), w=w.tolist(),
                sum_w=float(w.sum()), delta=delta.tolist(), alpha=float(np.clip(scale,.9,1.1)),
                r0_norm=float(np.linalg.norm(r0)))


def prior_prediction(model, source, inference_seed):
    return predict(model, source, [source.time+1], seed=inference_seed, mode='extrapolate',
                   source_type_first_day=True)[source.time+1]


def corrected(pred, source, calibration, gamma):
    labels = np.asarray(source.type_vocab)[source.cell_type.numpy()]
    return replace(pred, z=torch.from_numpy(calibration.apply(pred.z.numpy(), labels, gamma)))


@dataclass(frozen=True)
class CalibratedBranch:
    prior: object
    calibration: Calibration
    gamma: float

    def forecast(self, source, inference_seed):
        """Pure inference on an ordered E8.5 or E9.5 Snapshot. Returns raw z and normalized mass in Prediction."""
        if source.time not in (0, 1):
            raise ValueError('Expected a one-day forecast from an early snapshot')
        base = prior_prediction(self.prior, source, inference_seed)
        return corrected(base, source, self.calibration, self.gamma)
