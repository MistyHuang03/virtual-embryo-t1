"""One-day grouped BW transport in the raw coordinate system of the fixed decoder."""
from dataclasses import dataclass, fields
from typing import NamedTuple

import numpy as np


class Forecast(NamedTuple):
    z: np.ndarray
    zero: np.ndarray
    growth: np.ndarray


def _sym(a):
    return (a + a.T) / 2


def _spectral(a, function, *, positive=True):
    values, vectors = np.linalg.eigh(_sym(a))
    if positive and np.any(values <= 0):
        raise ValueError('Expected a positive definite covariance or transport')
    return _sym((vectors * function(values)) @ vectors.T)


def bures(source, target):
    root = _spectral(source, np.sqrt)
    inv = _spectral(source, lambda x: 1 / np.sqrt(x))
    return _sym(inv @ _spectral(root @ target @ root, np.sqrt) @ inv)


def _neighbors(query, centers, anchors, sigma):
    dist2 = ((centers[anchors] - query) ** 2).sum(axis=1)
    nearest = np.argsort(dist2, kind='stable')[:3]
    diff = dist2[nearest] - dist2[nearest[0]]
    mass = np.exp(-diff / (2 * sigma**2)) if sigma > 0 else (diff == 0).astype(float)
    return anchors[nearest], mass / mass.sum()


def _prior(index, weight, delta, log_a, growth):
    shift = weight @ delta[index]
    operator = _spectral(np.tensordot(weight, log_a[index], axes=1), np.exp, positive=False)
    rate = np.clip(np.exp(weight @ np.log(growth[index])), 0.5, 2.)
    return shift, operator, rate


def _coordinates(z, labels):
    z, labels = np.asarray(z), np.asarray(labels)
    if z.ndim != 2 or not all(z.shape) or z.dtype.kind != 'f' or not np.isfinite(z).all():
        raise ValueError('Expected finite raw floating-point z[N,d]')
    if labels.shape != (len(z),) or not all(isinstance(s, str) and s for s in labels):
        raise ValueError('Expected one nonempty coarse type name per source row')
    return z.astype(np.float64, copy=False), labels.astype(str, copy=False)


@dataclass(frozen=True)
class AffineBW:
    # All rows indexed by names, stage axis 0=E8.5, 1=E9.5. Covariances use ddof=1.
    model_id: str
    config: np.ndarray
    names: np.ndarray
    counts: np.ndarray
    global_mean: np.ndarray
    global_cov: np.ndarray
    means: np.ndarray  # For an absent group, use that stage's global mean; see counts.
    covariances: np.ndarray  # Zero placeholder for groups with fewer than two observations.
    center: np.ndarray
    shrinkage: np.ndarray
    ratios: np.ndarray
    anchors: np.ndarray
    sigma: float
    regularized: np.ndarray  # [stage, anchor ordinal, d, d]
    neighbor_index: np.ndarray  # Class indices; unused positions are -1 with zero mass.
    neighbor_mass: np.ndarray
    delta: np.ndarray
    operator: np.ndarray
    log_operator: np.ndarray
    damped: np.ndarray
    growth: np.ndarray

    def save(self, path):
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            data = {f.name: archive[f.name] for f in fields(cls)}
        data['model_id'] = data['model_id'].item()
        data['sigma'] = data['sigma'].item()
        return cls(**data)

    def predict_latent(self, z, source_types, *, source_stage, model_id):
        """Use raw fixed-encoder z and aligned celltype_coarse strings; return same-order z and masses.

        Supply the complete observed source cohort in one call. E8.5 uses fitted centers.
        E9.5 centers each class on its own observed cohort before a one-day step. No RNG.
        """
        x, labels = _coordinates(z, source_types)
        if source_stage not in ('E8.5', 'E9.5') or model_id != self.model_id or x.shape[1] != self.center.shape[1]:
            raise ValueError('Incompatible source stage or latent feature space')
        ids = {s: i for i, s in enumerate(self.names)}
        endpoint, rates = np.empty_like(x), np.empty(len(x))
        for name in np.unique(labels):
            mask = labels == name
            block = x[mask]
            j = ids.get(name)
            if j is None:
                center = self.global_mean[0] if source_stage == 'E8.5' else block.mean(axis=0)
                near, mass = _neighbors(center, self.center, self.anchors, self.sigma)
                shift, a, g = _prior(near, mass, self.delta, self.log_operator, self.growth)
                b = (1 - self.config[2]) * np.eye(x.shape[1]) + self.config[2] * a
            else:
                center = self.center[j] if source_stage == 'E8.5' else block.mean(axis=0)
                shift, b, g = self.delta[j], self.damped[j], self.growth[j]
            endpoint[mask] = center + shift + (block - center) @ b.T
            rates[mask] = g
        return Forecast(endpoint, np.full(len(x), 1 / len(x)), rates / rates.sum())

    def predict_expression(self, decoder, expression, gene_names, source_types, *, source_stage, arm, output_seed):
        """Expression must be log1p(CP10000 over all original genes) in decoder.output_genes order.

        Return (Forecast, ExpressionTransfer). Transfer includes source_indices in the input row order.
        The fixed encoder aligns its selected features by ID, and the fixed decoder returns all genes.
        """
        from .expression_transport import transfer_with_fixed_decoder
        from .stage2 import _streams
        if decoder.model_id != self.model_id or not np.array_equal(gene_names, decoder.output_genes):
            raise ValueError('Incompatible fixed decoder or output gene order')
        if arm not in ('zero', 'growth') or output_seed not in (17, 29, 43):
            raise ValueError('Invalid branch or output seed')
        start = decoder.encode(expression, gene_names)
        forecast = self.predict_latent(start, source_types, source_stage=source_stage, model_id=decoder.model_id)
        result = transfer_with_fixed_decoder(decoder, expression, start, forecast.z, getattr(forecast, arm),
                                             *_streams(output_seed), renormalize_target_sum=10000.)
        return forecast, result


def fit(z0, type0, z1, type1, config, model_id):
    x, y = _coordinates(z0, type0), _coordinates(z1, type1)
    if min(len(x[0]), len(y[0])) < 2 or x[0].shape[1] != y[0].shape[1]:
        raise ValueError('Both fit snapshots must have matching coordinates and at least two rows')
    kappa, ridge, gamma = config
    if not (kappa > 0 and 0 < ridge <= 1 and 0 <= gamma <= 1):
        raise ValueError('Invalid shrinkage or damping')
    names = np.union1d(x[1], y[1])
    k, d = len(names), x[0].shape[1]
    identity = np.eye(d)
    counts = np.zeros((2, k), dtype=np.int64)
    means = np.empty((2, k, d))
    covs = np.zeros((2, k, d, d))
    global_mean = np.stack([z.mean(axis=0) for z, _ in (x, y)])
    global_cov = np.stack([np.atleast_2d(np.cov(z.T, ddof=1)) for z, _ in (x, y)])
    for t, (z, labels) in enumerate((x, y)):
        for j, name in enumerate(names):
            group = z[labels == name]
            counts[t, j] = len(group)
            means[t, j] = group.mean(axis=0) if len(group) else global_mean[t]
            if len(group) > 1:
                covs[t, j] = np.cov(group.T, ddof=1)
    n = counts.min(axis=0)
    shrink = n / (n + kappa)
    proportions = (counts + 1) / (counts.sum(axis=1, keepdims=True) + k)
    ratios = proportions[1] / proportions[0]
    center = np.where(counts[0, :, None] > 0, means[0], means[1])
    anchors = np.flatnonzero(n >= 20)
    if not len(anchors):
        raise ValueError('No shared anchor with at least 20 rows per stage')
    pairs = np.triu_indices(len(anchors), k=1)
    distances = np.linalg.norm(center[anchors[pairs[0]]] - center[anchors[pairs[1]]], axis=1)
    sigma = float(np.median(distances)) if len(distances) else 0.
    delta = np.empty((k, d))
    a, log_a = np.empty((k, d, d)), np.empty((k, d, d))
    growth = np.empty(k)
    reg = np.empty((2, len(anchors), d, d))
    neighbor_index = np.full((k, 3), -1, dtype=np.int64)
    neighbor_mass = np.zeros((k, 3))
    for pos, j in enumerate(anchors):
        w = shrink[j]
        for t in (0, 1):
            pooled = w * covs[t, j] + (1 - w) * global_cov[t]
            reg[t, pos] = (1 - ridge) * pooled + ridge * np.trace(global_cov[t]) / d * identity
        a[j] = bures(reg[0, pos], reg[1, pos])
        log_a[j] = _spectral(a[j], np.log)
        delta[j] = w * (means[1, j] - means[0, j]) + (1 - w) * (global_mean[1] - global_mean[0])
        growth[j] = np.clip(ratios[j] ** w, 0.5, 2.)
    for j in np.flatnonzero(n < 20):
        near, mass = _neighbors(center[j], center, anchors, sigma)
        neighbor_index[j, :len(near)], neighbor_mass[j, :len(near)] = near, mass
        shift, a[j], prior_g = _prior(near, mass, delta, log_a, growth)
        log_a[j] = _spectral(a[j], np.log)
        w = shrink[j]
        delta[j] = w * (means[1, j] - means[0, j]) + (1 - w) * shift
        growth[j] = np.clip(ratios[j] ** w * prior_g ** (1 - w), 0.5, 2.)
    return AffineBW(model_id, np.asarray(config), names, counts, global_mean, global_cov, means, covs,
                    center, shrink, ratios, anchors, sigma, reg, neighbor_index, neighbor_mass, delta,
                    a, log_a, (1 - gamma) * identity + gamma * a, growth)
