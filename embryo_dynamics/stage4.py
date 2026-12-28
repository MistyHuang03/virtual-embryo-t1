"""Fit Route3 on the frozen training rows and score the two branches on the stage-0 holdout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import sys
import tracemalloc

import anndata as ad
import h5py
import numpy as np
from scipy import sparse
import torch

from .diagnostics_early import NAMES
from .full_gene_transport import MODES, SelectedCSC, fit_tables, geometry_id, transfer_to_h5ad
from .metrics.t1 import T1Scorer
from .real_t1 import CODE, checksum, write_json
from .stage1 import STAGE0, early_splits
from .stage2 import _scores
from .stage3_expression import check_expression
from .train import load_checkpoint

STAGE3 = CODE / 'runs/astra-stage3-01'
ARMS = ('zero', 'growth')
TABLE = 'prototype-expression.h5'


def read(path):
    return json.loads(path.read_text())


def verify(path, expected):
    value = checksum(path)
    if value != expected:
        raise ValueError(f'Checksum mismatch: {path}')
    return value


def stage3_artifacts(root):
    release = read(root / 'release/manifest.json')
    freeze_hash = verify(root / 'freeze.json', release['freeze_sha256'])
    freeze = read(root / 'freeze.json')
    if not all(freeze['stage4_eligible_3A'][a] for a in ARMS):
        raise ValueError('Stage 3A eligibility missing')
    required = ['3A-final/train-prototypes.npz', 'expression-A-final/controls.json'] + [
        f'expression-A-final/3A-final-{arm}.json' for arm in ARMS]
    hashes = {k: verify(root / k, freeze['evidence_sha256'][k]) for k in required}
    models = {}
    files = {m['file']: m for m in release['models']}
    for arm in ARMS:
        file = f'3A-final-{arm}.pt'
        hashes['release/' + file] = verify(root / 'release' / file, files[file]['sha256'])
        models[arm] = load_checkpoint(root / 'release' / file)
        if models[arm].config.uot_growth != (arm == 'growth'):
            raise ValueError('Wrong growth mode')
    if geometry_id(models['zero'].motion) != geometry_id(models['growth'].motion):
        raise ValueError('Stage 3A branches must share prototype geometry')
    return models, dict(freeze_sha256=freeze_hash, evidence=hashes)


def paths_for(data):
    return [data / (n + '_RNA.h5ad') for n in NAMES]


def selected_input(path, rows):
    with h5py.File(path) as f:
        selected = SelectedCSC(f['X'], rows)
        # Count CSC structural entries first, then scatter gene tiles directly into one CSR.
        # Explicit zeros or duplicate coordinates could change the structural count after
        # canonicalization. For the holdout index reserve space per row and compact at the end.
        counts = np.zeros(len(rows), dtype=np.int64)
        ids = f['X/indices']
        for j in range(0, len(ids), 262144):
            local = selected.lookup[ids[j:j+262144]]
            counts += np.bincount(local[local >= 0], minlength=len(rows))
        ptr = np.r_[0, np.cumsum(counts)]
        values = np.empty(ptr[-1], dtype=f['X/data'].dtype)
        indices = np.empty(ptr[-1], dtype=np.int32)
        cursor = ptr[:-1].copy()
        for j in range(0, selected.genes, 256):
            tile = selected.tile(j, min(j + 256, selected.genes))
            size = np.diff(tile.indptr)
            target = np.arange(tile.nnz) + np.repeat(cursor - tile.indptr[:-1], size)
            values[target] = tile.data
            indices[target] = tile.indices + j
            cursor += size
        if not np.array_equal(cursor, ptr[1:]):
            end = 0
            for i, stop in enumerate(cursor):
                begin = ptr[i]
                length = stop - begin
                values[end:end + length] = values[begin:stop]
                indices[end:end + length] = indices[begin:stop]
                ptr[i] = end
                end += length
            ptr[-1] = end
            values, indices = values[:end], indices[:end]
        return sparse.csr_matrix((values, indices, ptr), shape=(len(rows), selected.genes))


def memory():
    peak = tracemalloc.get_traced_memory()[1]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(traced_peak_bytes=peak, process_peak_rss_bytes=rss if sys.platform == 'darwin' else 1024*rss)


def fit(data, out, upstream):
    out.mkdir(parents=True, exist_ok=False)
    models, upstream_ids = stage3_artifacts(upstream)
    stages, records = early_splits(data / 'latents', STAGE0)
    old = read(STAGE0 / 'manifest.json')
    rows, assignments, genes = [], [], None
    model = models['zero']
    with np.load(upstream / '3A-final/train-prototypes.npz') as arc:
        for i, (n, stage, path) in enumerate(zip(NAMES, stages, paths_for(data))):
            r, k = arc[n + '_source_row'], arc[n + '_prototype']
            np.testing.assert_array_equal(r, np.flatnonzero(stage.split == 'train'))
            kinds = getattr(model.motion, 'labels' + str(i)).numpy()
            np.testing.assert_array_equal(np.asarray(model.type_vocab)[kinds[k]], stage.types[r])
            np.testing.assert_allclose(np.bincount(k, minlength=len(kinds)) / len(k),
                                       getattr(model.motion, 'mass' + str(i)).numpy(), atol=1e-14)
            records[n]['expression_sha256'] = verify(path, old['inputs'][n]['expression_sha256'])
            with h5py.File(path) as f:
                names = f['var/_index'].asstr()[:]
                np.testing.assert_array_equal(f['obs/_index'].asstr()[:], stage.barcodes)
                if genes is not None:
                    np.testing.assert_array_equal(names, genes)
                genes = names
            rows.append(r)
            assignments.append(k)
    total = sum(len(r) for r in rows)
    if total != 27080 or len(genes) != 32285:
        raise ValueError('Unexpected training panel')
    controls = read(upstream / 'expression-A-final/controls.json')
    for n in NAMES:
        if controls['holdout_hashes'][n] != records[n]['holdout_sha256']:
            raise ValueError('Stage 3 holdout differs')
    write_json(out / 'protocol.json', dict(stage=4, stage3=upstream_ids, inputs=records,
               geometry_id=geometry_id(model.motion), training_rows=total, genes=len(genes),
               prototypes=[len(model.motion.mass0), len(model.motion.mass1)],
               bandwidth_factor=model.config.uot_bandwidth, bandwidth=float(model.motion.median_nn)*model.config.uot_bandwidth,
               kappa=30, unique_extrapolation=0.25, effective_time_early=1,
               positive_log_sd='anchor prototype, pooled sample SD fallback', batch_size=64,
               train_row_block=1024, gene_tile=256, output_seed=17, score_seed=0,
               gates='DES/DCS > copy; MMD2 < copy; CSS <= 0.9 of each paired control; |nonzero - truth| <= 0.02'))
    fit_tables(paths_for(data), rows, assignments, model.motion, out / TABLE, genes)
    with h5py.File(out / TABLE) as f:
        cap = f['positive_max'][:]
        counts = dict(active_genes=int((cap > 0).sum()), training_zero_genes=int((cap == 0).sum()))
    write_json(out / 'fit.json', dict(sha256=checksum(out / TABLE), **counts, **memory()))


def generate(data, out, upstream, arm):
    verify(out / TABLE, read(out / 'fit.json')['sha256'])
    models, ids = stage3_artifacts(upstream)
    protocol = read(out / 'protocol.json')
    if protocol['stage3'] != ids:
        raise ValueError('Upstream release changed')
    stages, records = early_splits(data / 'latents', STAGE0)
    n = NAMES[0]
    rows = np.load(STAGE0 / (n + '_holdout_rows.npy'))
    path = paths_for(data)[0]
    verify(path, protocol['inputs'][n]['expression_sha256'])
    x = selected_input(path, rows)
    with h5py.File(path) as f:
        genes = f['var/_index'].asstr()[:]
    model = models[arm]
    source = stages[0].snapshot(rows, model.type_vocab)
    output = out / ('Route3-' + arm + '.h5ad')
    idx, ess = transfer_to_h5ad(out / TABLE, model, source, x, stages[0].barcodes[rows], genes, 1, MODES[0], output)
    chk = read(upstream / ('expression-A-final/3A-final-' + arm + '.json'))
    source_hash = sha256(idx.tobytes()).hexdigest()
    if source_hash != chk['source_indices_sha256'] or abs(chk['ESS'] - ess) > 1e-8:
        raise ValueError('Resampling differs from the paired stage 3A control')
    with h5py.File(output) as f:
        if f['X'].attrs['encoding-type'] != 'csr_matrix' or any(f['X'][k].compression != 'lzf'
                                                                for k in ('indptr','indices','data')):
            raise ValueError('Output requires LZF-compressed CSR')
    expected_shape = x.shape
    del x
    a = ad.read_h5ad(output)
    np.testing.assert_array_equal(a.var_names, genes)
    np.testing.assert_array_equal(a.obs['source_particle_index'], idx)
    np.testing.assert_array_equal(a.obs[n + '_source_barcode'], stages[0].barcodes[rows[idx]])
    if (a.X.shape != expected_shape or not sparse.isspmatrix_csr(a.X) or a.uns['pre_resample_ess'] != ess or
            not np.isfinite(a.X.data).all() or np.any(a.X.data <= 0)):
        raise ValueError('Invalid expression output')
    a.X.check_format(full_check=True)
    write_json(out / ('generated-' + arm + '.json'), dict(file=output.name, sha256=checksum(output),
               source_indices_sha256=source_hash, ESS=ess, distinct_sources=len(np.unique(idx)), nnz=a.X.nnz,
               shape=list(a.shape), **memory()))


def score(data, out, upstream):
    protocol, fit_report = read(out / 'protocol.json'), read(out / 'fit.json')
    _, upstream_hash = stage3_artifacts(upstream)
    if protocol['stage3'] != upstream_hash:
        raise ValueError('Upstream release changed')
    verify(out / TABLE, fit_report['sha256'])
    cells = []
    for path, n in zip(paths_for(data), NAMES):
        verify(path, protocol['inputs'][n]['expression_sha256'])
        rowfile = STAGE0 / (n + '_holdout_rows.npy')
        verify(rowfile, protocol['inputs'][n]['holdout_sha256'])
        cells.append(selected_input(path, np.load(rowfile)).toarray(order='C'))
    x, y = cells
    truth_rate = np.count_nonzero(y) / y.size
    scorer = T1Scorer(y, x, seed=0)
    copy = _scores(scorer, x)
    control = read(upstream / 'expression-A-final/controls.json')
    if copy != control['copy'] or truth_rate != control['truth_rate']:
        raise ValueError('The recomputed copy baseline or truth rate differs')
    arms = {}
    for arm in ARMS:
        name = 'Route3-' + arm
        generated = read(out / ('generated-' + arm + '.json'))
        path = out / generated['file']
        verify(path, generated['sha256'])
        scores = _scores(scorer, ad.read_h5ad(path).X)
        css = read(upstream / ('expression-A-final/3A-final-' + arm + '.json'))['css_controls']
        checks = check_expression(scores, css, copy, truth_rate)
        checks['array_memory'] = max(fit_report['traced_peak_bytes'], generated['traced_peak_bytes']) < 10**9
        arms[name] = dict(scores=scores, css_controls=css, checks=checks, passed=all(checks.values()),
                          generated=generated)
        print(name, scores, checks, flush=True)
    write_json(out / 'freeze.json', dict(stage=4, all_passed=all(a['passed'] for a in arms.values()),
               protocol_sha256=checksum(out / 'protocol.json'), fit=fit_report, arms=arms, copy=copy,
               truth_rate=truth_rate, late_truth_read=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'fit', *ARMS, 'score'))
    parser.add_argument('--data', type=Path, default=CODE / 'data')
    parser.add_argument('--stage3', type=Path, default=STAGE3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'run':
        for action in ('fit', *ARMS, 'score'):
            subprocess.run([sys.executable, '-m', 'embryo_dynamics.stage4', action, '--data', args.data,
                            '--stage3', args.stage3, '--output', args.output], check=True)
        return
    torch.set_num_threads(1)
    if args.action != 'score':
        tracemalloc.start()
    if args.action == 'fit':
        fit(args.data, args.output, args.stage3)
    elif args.action == 'score':
        score(args.data, args.output, args.stage3)
        if not read(args.output / 'freeze.json')['all_passed']:
            raise SystemExit(1)
    else:
        generate(args.data, args.output, args.stage3, args.action)


if __name__ == '__main__':
    main()
