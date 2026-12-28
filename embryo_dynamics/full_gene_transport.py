"""Training-row prototype statistics and local, full-gene coupled hurdle transfer."""

from contextlib import ExitStack, closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
import os
from typing import NamedTuple

import anndata as ad
import h5py
import numpy as np
from scipy import sparse
from scipy.special import expit, logit
import torch

from .drift.unbalanced_ot import effective_time
from .expression_transport import coupled_hurdle_transfer, systematic_resample_indices, validate_target_sum
from .predict import predict


class SelectedCSC:
    """Read selected original rows from a backed CSC matrix, in contiguous gene tiles."""

    def __init__(self, group, rows):
        n, self.genes = group.attrs['shape']
        if group.attrs['encoding-type'] != 'csc_matrix':
            raise ValueError('Expected a CSC expression archive')
        rows = np.asarray(rows)
        if rows.ndim != 1 or not len(rows) or np.any(np.diff(rows) <= 0) or rows[0] < 0 or rows[-1] >= n:
            raise ValueError('Source rows must be sorted, unique and in range')
        self.size = len(rows)
        self.lookup = np.full(n, -1, dtype=np.int32)
        self.lookup[rows] = np.arange(self.size)
        self.ptr = group['indptr'][:]
        self.group = group

    def tile(self, start, stop):
        ptr = self.ptr[start:stop + 1]
        begin, end = int(ptr[0]), int(ptr[-1])
        ids = self.lookup[self.group['indices'][begin:end]]
        positions = np.flatnonzero(ids >= 0)
        data = np.empty(len(positions), dtype=self.group['data'].dtype)
        # Sorted point selection reads only values of requested rows, even in a mixed HDF5 chunk.
        if len(positions):
            ds = self.group['data']
            with closing(ds.id.get_space()) as space, closing(h5py.h5s.create_simple(data.shape)) as memory:
                space.select_elements((positions + begin).astype('uint64')[:, None])
                ds.id.read(memory, space, data)
        counts = np.searchsorted(positions, ptr - begin)
        x = sparse.csc_matrix((data, ids[positions], counts), shape=(self.size, stop - start)).tocsr()
        x.sum_duplicates()
        x.eliminate_zeros()
        if not np.isfinite(x.data).all() or (x.data < 0).any():
            raise ValueError('Expected finite nonnegative expression')
        return x


class Stats(NamedTuple):
    size: np.ndarray
    positive: np.ndarray
    total: np.ndarray
    log_sum: np.ndarray
    log_sq: np.ndarray
    cap: np.ndarray


def prototype_stats(x, assignment, n_proto, block_size=1024):
    if not sparse.isspmatrix_csr(x) or not 1 <= block_size <= 1024:
        raise ValueError('Expected CSR input and 1 to 1024 rows per block')
    size = np.bincount(assignment, minlength=n_proto)
    if len(assignment) != x.shape[0] or len(size) != n_proto or np.any(size == 0):
        raise ValueError('Expected one assignment per cell and nonempty prototypes')
    pos, total, logs, squares = [np.zeros((n_proto, x.shape[1])) for _ in range(4)]
    cap = np.zeros(x.shape[1])
    for i in range(0, x.shape[0], block_size):
        v = x[i:i + block_size].astype(np.float64)
        v.sum_duplicates()
        v.eliminate_zeros()
        k = assignment[i:i + block_size]
        group = sparse.csr_matrix((np.ones(len(k)), (k, np.arange(len(k)))), shape=(n_proto, len(k)))
        np.maximum.at(cap, v.indices, v.data)
        total += (group @ v).toarray()
        np.log(v.data, out=v.data)
        logs += (group @ v).toarray()
        np.square(v.data, out=v.data)
        squares += (group @ v).toarray()
        v.data.fill(1)
        pos += (group @ v).toarray()
    return Stats(size, pos, total, logs, squares, cap)


def log_sd(n, total, square):
    variance = (square - total**2 / np.maximum(n, 1)) / np.maximum(n - 1, 1)
    return np.clip(np.sqrt(np.maximum(variance, 0)), 0.1, 2.0)


def smooth(size, n, total, prior):
    return np.clip((n + 0.5) / (size + 1), 1e-4, 1 - 1e-4), (total + prior) / (n + 1)


FIELDS = ('p', 'm', 'delta_p', 'delta_m', 'sigma')
MODES = ('e85_to_e95_eval', 'extrapolate')


def parameter_tile(stats, labels, conditionals):
    """Return both chronological changes, indexed by early or late anchor respectively."""
    cap = np.maximum(stats[0].cap, stats[1].cap)
    active = cap > 0
    count, total, logs, squares = [sum(a[i][:, active].sum(0) for a in stats) for i in range(1, 5)]
    prior = total / count
    pooled_sd = log_sd(count, logs, squares)
    params = [smooth(s.size[:, None], s.positive[:, active], s.total[:, active], prior) for s in stats]
    shared = np.intersect1d(*labels)
    type_change = {}
    for kind in shared:
        by_type = []
        for s, kinds in zip(stats, labels):
            mask = kinds == kind
            by_type.append(smooth(s.size[mask].sum(), s.positive[mask][:, active].sum(0),
                                  s.total[mask][:, active].sum(0), prior))
        (pa, ma), (pb, mb) = by_type
        type_change[kind] = logit(pb) - logit(pa), np.log(mb) - np.log(ma)
    for i, cond in enumerate(conditionals):
        s, other = stats[i], stats[1 - i]
        p, m = params[i]
        other_p, other_m = params[1 - i]
        mapped_p = cond @ other_p
        mapped_m = (cond @ (other_p * other_m)) / mapped_p
        sign = 1 if i == 1 else -1
        dp = sign * (logit(p) - logit(mapped_p))
        dm = sign * (np.log(m) - np.log(mapped_m))
        eff = np.minimum(s.size, 1 / (cond**2 @ (1 / other.size)))[:, None]
        eff_pos = np.minimum(s.positive[:, active], eff * mapped_p)
        lp, lm = eff / (eff + 30), eff_pos / (eff_pos + 30)
        dp *= lp
        dm *= lm
        for kind, (cp, cm) in type_change.items():
            mask = labels[i] == kind
            dp[mask] += (1 - lp[mask]) * cp
            dm[mask] += (1 - lm[mask]) * cm
        if i == 1:
            unique = ~np.isin(labels[i], shared)
            dp[unique] *= 0.25
            dm[unique] *= 0.25
        sd = np.where(s.positive[:, active] < 5, pooled_sd,
                      log_sd(s.positive[:, active], s.log_sum[:, active], s.log_sq[:, active]))
        for field, part in zip(FIELDS, (p, m, dp, dm, sd)):
            table = np.full((len(s.size), len(cap)), 0.1 if field == 'sigma' else 0., dtype='f4')
            table[:, active] = part
            yield MODES[i], field, table


def geometry_id(motion):
    digest = sha256()
    for key in ('centers0', 'centers1', 'mass0', 'mass1', 'labels0', 'labels1', 'p_forward',
                'p_backward', 'median_nn'):
        digest.update(getattr(motion, key).detach().cpu().contiguous().numpy().tobytes())
    digest.update(np.float64(motion.cfg.uot_bandwidth).tobytes())
    if motion.cfg.uot_within_type_kernel:
        digest.update(b'within_type_kernel=1')
    return digest.hexdigest()


def fit_tables(paths, rows, assignments, motion, output, gene_order, tile_width=256):
    labels = [motion.labels0.numpy(), motion.labels1.numpy()]
    conds = [motion.p_forward.numpy().astype('f8'), motion.p_backward.T.numpy().astype('f8')]
    for cond in conds:
        np.testing.assert_allclose(cond.sum(1), 1, rtol=1e-6)
        if not np.isfinite(cond).all() or np.any(cond < 0):
            raise ValueError('Invalid conditional transport weights')
    with ExitStack() as stack:
        inputs = [SelectedCSC(stack.enter_context(h5py.File(p))['X'], r) for p, r in zip(paths, rows)]
        dest = stack.enter_context(h5py.File(output, 'x'))
        dest.attrs['geometry_id'] = geometry_id(motion)
        dest.create_dataset('genes', data=np.asarray(gene_order, dtype=h5py.string_dtype()))
        n = len(gene_order)
        if any(x.genes != n for x in inputs):
            raise ValueError('Expression gene count differs')
        dest.create_dataset('positive_max', shape=(n,), dtype='f4')
        for mode, kinds in zip(MODES, labels):
            g = dest.create_group(mode)
            for name in FIELDS:
                g.create_dataset(name, (len(kinds), n), dtype='f4', chunks=(len(kinds), min(tile_width,n)),
                                 compression='lzf')
        for j in range(0, n, tile_width):
            stop = min(j + tile_width, n)
            sl = slice(j, stop)
            stats = [prototype_stats(x.tile(j, stop), a, len(k)) for x, a, k in zip(inputs, assignments, labels)]
            dest['positive_max'][sl] = np.maximum(stats[0].cap, stats[1].cap)
            for mode, key, table in parameter_tile(stats, labels, conds):
                dest[mode][key][:, sl] = table


def endpoint(p, m, dp, dm, horizon, shortcut=True):
    if horizon == 0 and shortcut:
        return p, m
    move = p > 0
    if shortcut:
        move &= (np.abs(dp) >= 1e-6) | (np.abs(dm) >= 1e-6)
    p2, m2 = p.copy(), m.copy()
    p2[move] = expit(logit(p[move]) + horizon * dp[move])
    m2[move] = np.exp(np.log(m[move]) + horizon * dm[move])
    return p2, m2


def mixture_tiles(group, horizon, tile_width=256):
    if not np.isfinite(horizon) or horizon < 0:
        raise ValueError('Expected a finite nonnegative effective time')
    for j in range(0, group['p'].shape[1], tile_width):
        sl = slice(j, j + tile_width)
        p, m, dp, dm, sd = (group[k][:, sl] for k in FIELDS)
        p2, m2 = endpoint(p, m, dp, dm, horizon)
        yield sl, (p, p * m, p2, p2 * m2, sd)


class LocalMixture:
    """Spool the five horizon-specific tables once. Read only one prototype tile per cell batch."""

    def __init__(self, stream, group, horizon):
        self.stream = stream
        self.n_proto, self.n_genes = group['p'].shape
        self.columns = []
        for sl, tables in mixture_tiles(group, horizon):
            self.columns.append((sl, tables[0].shape[1]))
            for table in tables:
                stream.write(table.tobytes(order='C'))
        stream.flush()

    def parameters(self, weights, active):
        self.stream.seek(0)
        params = [np.empty((len(weights), self.n_genes), dtype='f4') for _ in range(6)]
        for sl, width in self.columns:
            shape = (5, self.n_proto, width)
            tables = np.fromfile(self.stream, dtype='f4', count=5*self.n_proto*width).reshape(shape)
            for out, tile in zip(params, mix_parameters(weights, tables, active[sl])):
                out[:, sl] = tile
        return params


def mix_parameters(weights, tables, active):
    p1, m1, p2, m2, sd = (weights @ t for t in tables)
    np.divide(m1, p1, out=m1, where=active)
    np.divide(m2, p2, out=m2, where=active)
    mu = np.zeros_like(m2)
    np.log(m2, out=mu, where=active)
    # Row-local scratch also preserves the exact inactive-gene sentinel.
    for row, sigma in zip(mu, sd):
        row[active] -= 0.5 * sigma[active]**2
    sd[:, ~active] = 0.1
    return p1, m1, p2, m2, mu, sd


@torch.no_grad()
def transfer_to_h5ad(table_path, model, source, x, source_barcodes, genes, target, mode, path, seed=17,
                     batch_size=64, *, renormalize_target_sum: float | None = None):
    """Write equal-weight CSR rows incrementally, with ordered ancestor indices and source barcodes."""
    validate_target_sum(renormalize_target_sum)
    if mode not in MODES or not 1 <= batch_size <= 64:
        raise ValueError('Unknown mode or batch size outside [1,64]')
    if x.shape != (len(source.z), len(genes)) or len(source_barcodes) != x.shape[0]:
        raise ValueError('Source coordinates, expression and metadata must align')
    forward = mode == MODES[0]
    if mode == 'extrapolate' and target == source.time == 1:
        model.check_snapshot(source)
        if source.sample_weight is not None and not (source.sample_weight == source.sample_weight[0]).all():
            raise ValueError('Prototype transport requires equal source particles')
        raw = np.full(len(source.z), 1 / len(source.z))
        h = 0.
    else:
        forecast = predict(model, source, [target], seed=seed, mode=mode)[target]
        h = 1. if forward else effective_time(target - source.time, model.motion.gamma)
        raw = forecast.weight.numpy()
    w = raw.astype(np.float64)
    w /= w.sum()
    ess = float(1 / (w @ w))
    resample, transfer = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    idx = systematic_resample_indices(raw, len(raw), resample) if model.config.uot_growth else np.arange(len(w))
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(dir=path.parent) as tmp, TemporaryFile(dir=tmp) as stream:
        with h5py.File(table_path) as f:
            if f.attrs['geometry_id'] != geometry_id(model.motion):
                raise ValueError('Expression tables belong to another prototype geometry')
            np.testing.assert_array_equal(f['genes'].asstr()[:], genes)
            cap = f['positive_max'][:]
            mixture = LocalMixture(stream, f[mode], h)
        staging = Path(tmp) / 'prediction.h5ad'
        _write_blocks(staging, model, source, x, source_barcodes, genes, forward, idx, ess,
                      mixture, cap, transfer, batch_size, renormalize_target_sum)
        os.link(staging, path)
    return idx, ess


def _write_blocks(path, model, source, x, source_barcodes, genes, forward, idx, ess,
                  mixture, cap, transfer, batch_size, renormalize_target_sum):
    active = cap > 0
    u = model.to_work(source.z)
    result = ad.AnnData(sparse.csr_matrix((len(idx), len(genes)), dtype='f4'))
    result.var_names = genes
    result.obs['source_particle_index'] = idx
    result.obs[('E8.5' if forward else 'E9.5') + '_source_barcode'] = np.asarray(source_barcodes)[idx]
    result.uns['pre_resample_ess'] = ess
    result.write_h5ad(path, compression='lzf')
    with h5py.File(path, 'r+') as f:
        group = f['X']
        for field, dtype in [('data', 'f4'), ('indices', 'i4')]:
            del group[field]
            group.create_dataset(field, (0,), dtype=dtype, maxshape=(None,), chunks=(65536,), compression='lzf')
        offset = 0
        for j in range(0, len(idx), batch_size):
            rows = idx[j:j + batch_size]
            kernel = model.motion.kernel_weights(u[rows], forward, labels=source.cell_type[rows]).numpy().astype('f4')
            params = mixture.parameters(kernel, active)
            block = coupled_hurdle_transfer(x[rows], *params, cap, transfer,
                                            renormalize_target_sum=renormalize_target_sum)
            del params
            end = offset + block.nnz
            if end > np.iinfo(np.int32).max:
                raise ValueError('CSR output exceeds the int32 pointer range')
            for key in ('data', 'indices'):
                ds = group[key]
                ds.resize((end,))
                ds[offset:end] = getattr(block, key)
            group['indptr'][j + 1:j + len(rows) + 1] = offset + block.indptr[1:]
            offset = end
