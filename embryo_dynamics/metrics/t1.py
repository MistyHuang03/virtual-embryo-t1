"""Four primary Virtual Embryo T1 metrics, using equal-weight cells."""
from collections.abc import Mapping
from math import isfinite

import numpy as np
from scipy import sparse
from scipy.stats import mannwhitneyu, rankdata
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import rbf_kernel


UPSTREAM_REVISION = 'cc3859ab2a2305efc4544815d3f44f660efa77d4'
T1_WEIGHTS = dict(de_score=0.25, de_direction=0.25, mmd_u=0.30, variogram=0.20)
T1_VAL_ANCHORS = {
    'de_score': (0.0, 0.8464),
    'de_direction': (0.0, 0.7901),
    'mmd_u': (0.08359, 0.00406),
    'variogram': (0.005219, 0.000158),
}
LOWER_IS_BETTER = {'mmd_u', 'variogram'}
REPORT_DIGITS = dict(de_score=4, de_direction=4, mmd_u=5, variogram=6)


def _matrix(value):
    value = value.toarray() if sparse.issparse(value) else np.asarray(value)
    if (value.ndim != 2 or value.shape[0] < 2 or value.shape[1] < 2
            or value.dtype.kind not in 'fiu' or not np.isfinite(value).all()):
        raise ValueError('评分需要有限实数矩阵，至少有两个样本和两个特征')
    return value.astype(np.float64) if value.dtype.kind in 'iu' else value


def _de_sets(target, reference, delta):
    if min(len(target), len(reference)) < 10:
        return np.array([], dtype=int), np.array([], dtype=int)
    # Test all features before applying the effect filter. Blocking changes only
    # the temporary memory needed by mannwhitneyu, not the BH denominator.
    p = np.empty(target.shape[1])
    for start in range(0, len(p), 256):
        cols = slice(start, start + 256)
        p[cols] = mannwhitneyu(target[:, cols], reference[:, cols],
                              axis=0, alternative='two-sided').pvalue
    return _significant_effects(p, delta)


def _significant_effects(p, delta):
    """Apply the common all-gene BH and signed effect thresholds."""
    p = np.nan_to_num(p, nan=1.0)
    order = np.argsort(p)
    ranks = np.arange(1, len(p) + 1)
    passed = ranks[p[order] <= 0.05 * (ranks / len(p))]
    significant = order[:passed[-1]] if len(passed) else order[:0]
    return significant[delta[significant] >= 0.25], significant[delta[significant] <= -0.25]


def _signed_overlap(delta, up, down):
    order = np.argsort(-np.asarray(delta, dtype=float))
    top = order[:len(up)]
    bottom = order[len(order) - len(down):]
    return (np.intersect1d(top, up).size + np.intersect1d(bottom, down).size) / (len(up) + len(down))


def _dcs(predicted_delta, true_delta, reference_mean):
    ranks = np.vstack([rankdata(np.asarray(x, dtype=float)) for x in
                       (predicted_delta, true_delta, reference_mean)])
    if np.any(np.ptp(ranks, axis=1) == 0):
        return 0.0
    c = np.corrcoef(ranks)
    pr, tr = c[0, 2], c[1, 2]
    if 1 - abs(pr) < 1e-6:
        return 0.0
    denom = np.sqrt(max((1 - pr**2) * (1 - tr**2), 1e-12))
    return float(np.clip((c[0, 1] - pr * tr) / denom, -1, 1))


def _sample_pair(n_pred, n_true, cap, seed):
    rng = np.random.default_rng(seed)
    pred_rows = rng.choice(n_pred, min(cap, n_pred), replace=False)
    true_rows = rng.choice(n_true, min(cap, n_true), replace=False)
    return pred_rows, true_rows, rng


def _mmd(a, b):
    # Direct differences reproduce the upstream bandwidth, including for near-duplicates.
    d2 = np.empty((len(b), len(b)), dtype=b.dtype)
    for start in range(0, len(b), 64):
        d2[start:start + 64] = np.sum((b[start:start + 64, None] - b[None, :]) ** 2, axis=-1)
    positive = d2[d2 > 0]
    if not len(positive):
        return None
    gamma = 1 / (np.median(positive) + 1e-9)
    total = 0.0
    for scale in (0.25, 0.5, 1.0, 2.0, 4.0):
        g = gamma * scale
        aa, bb, ab = rbf_kernel(a, a, gamma=g), rbf_kernel(b, b, gamma=g), rbf_kernel(a, b, gamma=g)
        np.fill_diagonal(aa, 0)
        np.fill_diagonal(bb, 0)
        total += aa.sum() / (len(a) * (len(a) - 1)) + bb.sum() / (len(b) * (len(b) - 1)) - 2 * ab.mean()
    return float(total / 5)


def _variogram(prediction, target, seed):
    a, b, rng = _sample_pair(len(prediction), len(target), 1500, seed)
    width = prediction.shape[1]
    if width == 2:
        # The two possible ordered pairs give identical absolute differences.
        pred = np.mean(np.abs(prediction[a, 0] - prediction[a, 1]) ** 0.5)
        true = np.mean(np.abs(target[b, 0] - target[b, 1]) ** 0.5)
        return float(np.square(pred - true))
    i, j = rng.integers(0, width, 20000), rng.integers(0, width, 20000)
    keep = i != j
    i, j = i[keep], j[keep]
    if not len(i):
        return None
    errors = np.empty(len(i), dtype=np.result_type(prediction.dtype, target.dtype, np.float32))
    for start in range(0, len(i), 512):
        # Reduce along contiguous cells, matching upstream column gathering.
        cols = slice(start, start + 512)
        g, h = i[cols], j[cols]
        pred_diff = prediction.T[np.ix_(g, a)] - prediction.T[np.ix_(h, a)]
        true_diff = target.T[np.ix_(g, b)] - target.T[np.ix_(h, b)]
        va = (np.abs(pred_diff) ** 0.5).mean(1)
        vb = (np.abs(true_diff) ** 0.5).mean(1)
        errors[cols] = (va - vb) ** 2
    return float(errors.mean())


def aggregate(raw: Mapping, anchors: Mapping, weights: Mapping = T1_WEIGHTS):
    """Board skill and 0–100 total. The weights specify the declared metrics."""
    skills = {}
    for key in weights:
        floor, ceiling = anchors[key]
        value = raw.get(key)
        gap = abs(ceiling - floor)
        skills[key] = 0.0
        if value is not None and all(map(isfinite, (value, floor, ceiling))) and gap >= 1e-12:
            distance = value - ceiling if key in LOWER_IS_BETTER else ceiling - value
            denominator = gap + distance
            skills[key] = 1.0 if denominator <= 1e-9 else min(gap / denominator, 1.0)
    return dict(skill=skills, score=100 * sum(weights[key] * skills[key] for key in weights))


class T1Scorer:
    """Reuse target-only PCA and reference statistics across predictions."""

    def __init__(self, target, reference, *, seed: int = 0):
        self.target = _matrix(target)
        reference = _matrix(reference)
        if self.target.shape[1] != reference.shape[1]:
            raise ValueError('真值与 reference 的特征列须对齐')
        self.seed = seed
        self.reference_mean = reference.mean(axis=0)
        self.true_delta = self.target.mean(axis=0) - self.reference_mean
        self.up, self.down = _de_sets(self.target, reference, self.true_delta)
        self.chance = None
        if self.up.size or self.down.size:
            self.chance = max(_signed_overlap(sign * self.reference_mean, self.up, self.down)
                              for sign in (1, -1))
        self.pca = PCA(n_components=min(30, *self.target.shape), random_state=0).fit(self.target)

    def raw(self, prediction):
        prediction = _matrix(prediction)
        if prediction.shape[1] != self.target.shape[1]:
            raise ValueError('预测与真值的特征列须对齐')
        delta = prediction.mean(axis=0) - self.reference_mean
        truth_sd = np.std(self.true_delta)
        no_change = np.std(delta) < 0.01 * truth_sd
        des = None
        if self.chance is not None and truth_sd >= 1e-12:
            if no_change:
                des = 0.0
            elif self.chance < 1:
                overlap = _signed_overlap(delta, self.up, self.down)
                des = (overlap - self.chance) / (1 - self.chance)
        dcs = 0.0 if truth_sd < 1e-12 or no_change else _dcs(delta, self.true_delta, self.reference_mean)

        a, b, _ = _sample_pair(len(prediction), len(self.target), 2000, self.seed)
        mmd = _mmd(self.pca.transform(prediction[a]), self.pca.transform(self.target[b]))
        return dict(de_score=des, de_direction=dcs, mmd_u=mmd,
                    variogram=_variogram(prediction, self.target, self.seed))

    def score_validation(self, prediction):
        """Compute the four reported metrics and T1:val calibrated local score."""
        raw = self.raw(prediction)
        rounded = {key: None if value is None else round(value, REPORT_DIGITS[key])
                   for key, value in raw.items()}
        return dict(raw=raw, metrics=rounded, **aggregate(rounded, T1_VAL_ANCHORS))
