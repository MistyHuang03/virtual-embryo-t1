"""Equal-weight expression forecasts from weighted latent particles and paired hurdle parameters."""
from numbers import Integral, Real
from typing import NamedTuple

import anndata as ad
import numpy as np
from scipy import sparse


def _normalized_weights(weights):
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or not w.size or not np.isfinite(w).all() or w.min() < 0 or w.max() == 0:
        raise ValueError('weights must be a nonempty vector of finite nonnegative mass with positive sum')
    w = w / w.max()
    return w / w.sum()


def systematic_resample_indices(weights, n_samples, rng):
    """Sample sorted particle indices using a single uniform offset over equal-mass intervals."""
    if isinstance(n_samples, bool) or not isinstance(n_samples, Integral) or n_samples < 1:
        raise ValueError('n_samples must be a positive integer')
    w = _normalized_weights(weights)
    phase = rng.random()
    if n_samples == w.size and (w == w[0]).all():
        return np.arange(n_samples)
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    positions = (np.arange(n_samples, dtype=np.float64) + phase) / n_samples
    np.minimum(positions, np.nextafter(1., 0.), out=positions)
    return np.searchsorted(cdf, positions, side='right')


def _parameter(value, shape, name):
    v = np.asarray(value)
    if v.dtype.kind not in 'fiu' or not np.isfinite(v).all():
        raise ValueError(f'{name} must be finite and real')
    return np.broadcast_to(v, shape)


def validate_target_sum(target):
    if target is not None and (isinstance(target, bool) or not isinstance(target, Real)
                               or not np.isfinite(target) or target <= 0):
        raise ValueError('renormalize_target_sum must be finite and positive')


def _project_row(row, target):
    mask = row > 0
    values = row[mask].astype(np.float64)
    if not values.size:
        return
    peak = values.max()
    if peak + np.log(values.size) < 700:
        counts = np.expm1(values)
        total = counts.sum()
        if total <= 0 or abs(total - target) <= 1e-6 * target:
            return
    else:
        # Scale the counts before summing when a caller supplies large log expression.
        counts = np.exp(values - peak) * (-np.expm1(-values))
        total = counts.sum()
        log_ratio = peak + np.log(total) - np.log(target)
        if np.log1p(-1e-6) <= log_ratio <= np.log1p(1e-6):
            return
    projected = np.log1p((counts / total) * target)
    # A positive mathematical entry can underflow on the final CSR dtype conversion.
    row[mask] = np.maximum(projected, np.finfo(row.dtype).smallest_subnormal)


def coupled_hurdle_transfer(X_start, p1, m1, p2, m2, log_mean2, log_sd2, positive_max, rng,
                            positive_mode='sample', eps=1e-8, max_ratio=5., *,
                            renormalize_target_sum: float | None = None):
    """Transfer one resampled block to CSR. log_sd2 is the *SD* of log positive expression.

    The expression and parameters share gene order. Parameters may be scalars, gene vectors,
    or cell-by-gene arrays. A retained measured positive is rescaled in both positive modes.
    Only a newly detected value is drawn from the capped lognormal or set to its capped mean.
    """
    validate_target_sum(renormalize_target_sum)
    if positive_mode not in ('sample', 'mean'):
        raise ValueError('positive_mode must be sample or mean')
    if not np.isfinite(eps) or eps <= 0 or not np.isfinite(max_ratio) or max_ratio <= 0:
        raise ValueError('eps and max_ratio must be positive and finite')
    x = X_start.toarray() if sparse.issparse(X_start) else np.asarray(X_start)
    if x.ndim != 2 or x.dtype.kind not in 'fiu' or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('X_start must be a nonnegative finite cell-by-gene matrix')
    cap = np.asarray(positive_max)
    if cap.shape != (x.shape[1],) or cap.dtype.kind not in 'fiu' or not np.isfinite(cap).all():
        raise ValueError('positive_max must be a finite vector in expression gene order')
    active = cap > 0
    p1, m1, p2, m2, mu, sigma = (
        _parameter(v, x.shape, k) for k, v in [('p1', p1), ('m1', m1), ('p2', p2), ('m2', m2),
                                                ('log_mean2', log_mean2), ('log_sd2', log_sd2)])
    if (p1 < 0).any() or (p1 > 1).any() or (p2 < 0).any() or (p2 > 1).any():
        raise ValueError('Detection probabilities must lie in [0, 1]')
    if (m1 < 0).any() or (m2 < 0).any() or ((sigma <= 0) & active).any():
        raise ValueError('Positive means must be nonnegative and active log-space SDs strictly positive')

    out = np.array(x, dtype=np.result_type(x.dtype, np.float32), copy=True)
    # Row-local masks and draws keep transfer scratch independent of the total particle count.
    for i, row in enumerate(out):
        positive = row > 0
        decreasing = positive & active & (p2[i] < p1[i])
        keep = positive.copy()
        off = np.clip(1 - p2[i, decreasing] / np.maximum(p1[i, decreasing], eps), 0, 1)
        keep[decreasing] = rng.random(off.size) >= off
        row[positive & ~keep] = 0

        scale = keep & active & (m1[i] > eps) & (m1[i] != m2[i])
        ratio = np.minimum(m2[i, scale].astype(np.float64) / m1[i, scale], max_ratio)
        row[scale] = np.minimum(row[scale] * ratio, np.maximum(cap[scale], row[scale]))

        opening = ~positive & active & (p2[i] > p1[i])
        on = np.clip((p2[i, opening] - p1[i, opening]) / np.maximum(1 - p1[i, opening], eps), 0, 1)
        opening[opening] = rng.random(on.size) < on
        upper = cap[opening]
        if positive_mode == 'sample':
            log_draw = mu[i, opening] + sigma[i, opening] * rng.standard_normal(upper.size)
            # Cap in log coordinates as well, so large positive draws cannot overflow exp.
            draw = np.exp(np.minimum(log_draw, np.log(upper.astype(np.float64))))
        else:
            draw = m2[i, opening]
        row[opening] = np.minimum(draw, upper)
        if renormalize_target_sum is not None:
            _project_row(row, renormalize_target_sum)
    return sparse.csr_matrix(out)


class ExpressionTransfer(NamedTuple):
    expression: sparse.csr_matrix
    source_indices: np.ndarray
    pre_resample_ess: float


def _fixed_decoder_block(decoder, x, start, end, rng, mode, renormalize_target_sum):
    # Limit decoder-internal temporaries while retaining only the fields needed at the origin.
    a = decoder.decode(start, batch_size=8, return_parameters=True)
    p1, m1 = a['probability'], a['positive_mean']
    del a
    b = decoder.decode(end, batch_size=8, return_parameters=True)
    del b['X']
    sigma = np.exp(b.pop('positive_log_sd'))
    return coupled_hurdle_transfer(x, p1, m1, b['probability'], b['positive_mean'],
                                   b['positive_log_mean'], sigma, decoder._arrays['positive_max'], rng, mode,
                                   renormalize_target_sum=renormalize_target_sum)


def transfer_with_fixed_decoder(encoder_decoder, X_start_all, Z_start_all, Z_end_all, weights,
                                rng_resample, rng_transfer, batch_size=64, positive_mode='sample', *,
                                renormalize_target_sum: float | None = None):
    """Resample first, then transfer each output row independently using the fixed decoder.

    X_start_all must follow encoder_decoder.output_genes; Z arrays are raw decoder coordinates.
    Returned indices refer to input rows, including repeated origins in their sampled order.
    """
    validate_target_sum(renormalize_target_sum)
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if positive_mode not in ('sample', 'mean'):
        raise ValueError('positive_mode must be sample or mean')
    x = X_start_all.tocsr() if sparse.issparse(X_start_all) else np.asarray(X_start_all)
    z1, z2 = np.asarray(Z_start_all), np.asarray(Z_end_all)
    w = _normalized_weights(weights)
    if (x.shape != (w.size, len(encoder_decoder.output_genes)) or z1.ndim != 2
            or z1.shape != z2.shape or z1.shape != (w.size, encoder_decoder.latent_dim)):
        raise ValueError('Expression, raw coordinates and weights must align across input particles')
    idx = systematic_resample_indices(weights, w.size, rng_resample)
    blocks = []
    for start in range(0, idx.size, batch_size):
        rows = idx[start:start + batch_size]
        blocks.append(_fixed_decoder_block(encoder_decoder, x[rows], z1[rows], z2[rows], rng_transfer,
                                           positive_mode, renormalize_target_sum))
    return ExpressionTransfer(sparse.vstack(blocks, format='csr'), idx, float(1 / (w @ w)))


def write_transfer_h5ad(path, result, genes, source_barcodes, source_stage):
    """Write CSR expression in decoder gene order, input row ancestry and pre-resampling ESS."""
    barcodes = np.asarray(source_barcodes)
    idx = result.source_indices
    if (barcodes.ndim != 1 or idx.shape != (result.expression.shape[0],)
            or (idx < 0).any() or (idx >= len(barcodes)).any() or len(genes) != result.expression.shape[1]):
        raise ValueError('Output metadata are not aligned with sampled particles or genes')
    data = ad.AnnData(result.expression)
    data.var_names = list(genes)
    data.obs['source_particle_index'] = idx
    data.obs[f'{source_stage}_source_barcode'] = barcodes[idx].astype(str)
    data.uns['pre_resample_ess'] = result.pre_resample_ess
    data.write_h5ad(path, compression='lzf')
