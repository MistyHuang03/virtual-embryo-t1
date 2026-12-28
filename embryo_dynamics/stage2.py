"""Validate the expression layer on the stage-0 holdout and freeze three unscored Diag-2 outputs."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tracemalloc

import anndata as ad
import h5py
import numpy as np
from scipy import sparse
import torch

from encoder_decoder_v1 import EncoderDecoder
from .diagnostics_early import BASELINE, BASELINE_SHA, NAMES, load_early
from .expression_transport import transfer_with_fixed_decoder, write_transfer_h5ad
from .metrics.t1 import T1Scorer
from .predict import predict
from .real_t1 import CODE, checksum, loaded_rows, write_json
from .stage1 import STAGE0
from .train import load_checkpoint


SEEDS = (17, 29, 43)


def _csr_holdout(observed, rows):
    x = observed.X
    return sparse.hstack([x[:, j:j+256].tocsr()[rows] for j in range(0, observed.n_vars, 256)],
                         format='csr')


def _streams(seed):
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]


def _scores(scorer, x):
    if sparse.issparse(x):
        x = x.toarray(order='C')
    return dict(nonzero_fraction=np.count_nonzero(x) / x.size, **scorer.raw(x))


def _write_checked(path, result, encoder, stage, barcodes):
    write_transfer_h5ad(path, result, encoder.output_genes, barcodes, stage)
    with h5py.File(path) as f:
        if any(f['X'][key].compression != 'lzf' for key in ('data', 'indices', 'indptr')):
            raise ValueError(f'{path} requires LZF-compressed sparse arrays')
    loaded = ad.read_h5ad(path)
    x = loaded.X
    if not sparse.isspmatrix_csr(x) or not np.isfinite(x.data).all() or (x.data < 0).any():
        raise ValueError('Expected finite nonnegative CSR output')
    np.testing.assert_array_equal(loaded.var_names, encoder.output_genes)
    np.testing.assert_array_equal(loaded.obs['source_particle_index'], result.source_indices)
    np.testing.assert_array_equal(loaded.obs[f'{stage}_source_barcode'], barcodes[result.source_indices])
    if loaded.uns['pre_resample_ess'] != result.pre_resample_ess:
        raise ValueError('On-disk ESS differs')
    digest = sha256()
    for key in ('indptr', 'indices', 'data'):
        actual = getattr(x, key)
        np.testing.assert_array_equal(actual, getattr(result.expression, key))
        digest.update(memoryview(actual))
    return dict(file=path.name, shape=list(x.shape), nnz=x.nnz, csr_sha256=digest.hexdigest(),
                file_sha256=checksum(path), pre_resample_ess=result.pre_resample_ess)


def _early(encoder, model, stage, rows, x, truth, scratch):
    source = stage.snapshot(rows, model.type_vocab)
    future = predict(model, source, [1], seed=17)[1]
    weight = future.weight.numpy()
    np.testing.assert_array_equal(weight, np.full_like(weight, weight[0]))
    start, end = stage.z[rows], future.z.numpy()
    scorer = T1Scorer(truth.toarray(order='C'), x.toarray(order='C'), seed=0)
    truth_fraction = truth.count_nonzero() / np.prod(truth.shape)
    work = np.memmap(scratch/'control', mode='w+', dtype=np.float32, shape=x.shape)
    controls = {}
    for method in ('C', 'C_residual'):
        for i in range(0, len(rows), 64):
            sl = slice(i, i + 64)
            mean = encoder.decode(end[sl], batch_size=64)
            if method == 'C_residual':
                mean = np.maximum(0, x[sl].toarray() + mean - encoder.decode(start[sl], batch_size=64))
            work[sl] = mean
        controls[method] = _scores(scorer, work)
    historical = json.loads((STAGE0/'early_diagnostics.json').read_text())['expression']['raw']['dynamics_decode']
    for key, value in historical.items():
        if controls['C'][key] != value:
            raise ValueError(f'Stage-0 C replay differs for {key}: {controls["C"][key]} vs {value}')
    print('Stage-0 C reproduced exactly; scoring coupled outputs.', flush=True)
    del work
    tracemalloc.start()
    try:
        transfer_with_fixed_decoder(encoder, x[:64], start[:64], end[:64], weight[:64], *_streams(17))
        peak_bytes = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    coupled = {}
    for mode in ('sample', 'mean'):
        coupled[mode] = {}
        for seed in SEEDS:
            result = transfer_with_fixed_decoder(encoder, x, start, end, weight, *_streams(seed), positive_mode=mode)
            np.testing.assert_array_equal(result.source_indices, np.arange(len(rows)))
            scores = _scores(scorer, result.expression)
            checks = dict(nonzero_abs_error=float(abs(scores['nonzero_fraction'] - truth_fraction)),
                          css_reduction={k: 1 - scores['variogram']/v['variogram'] for k, v in controls.items()})
            coupled[mode][str(seed)] = dict(scores=scores, **checks)
            print(mode, seed, scores, checks, flush=True)
    passed = all(a['nonzero_abs_error'] <= .02 and min(a['css_reduction'].values()) >= .10
                 for runs in coupled.values() for a in runs.values())
    return dict(n_start=x.shape[0], n_truth=truth.shape[0], n_genes=x.shape[1], truth_nonzero_fraction=truth_fraction,
                controls=controls, coupled=coupled, stage0_C_exact=True, uniform_source_order_checked=True,
                raw_endpoint_sha256=sha256(np.ascontiguousarray(end)).hexdigest(), batch64_peak_bytes=peak_bytes,
                checks_passed=bool(passed and peak_bytes < 80_000_000))


def _diag2(encoder, stage, holdout, truth, output):
    old = BASELINE.parent
    rows = loaded_rows(old/'E9.5_reference_rows.npy', len(stage.z), 1706)
    indices = np.searchsorted(holdout, rows)
    np.testing.assert_array_equal(holdout[indices], rows)
    x = truth[indices]
    start = encoder.encode(x, encoder.output_genes)
    np.testing.assert_allclose(start, stage.z[rows], rtol=2e-5, atol=5e-5)
    archive = old/'forecast.npz'
    with np.load(archive, allow_pickle=False) as f:
        if f['model_id'].item() != encoder.model_id or f['time'].item() != 2:
            raise ValueError('Frozen Diag-2 forecast has an unexpected model or time')
        np.testing.assert_array_equal(f['source_row'], rows)
        end, weight = f['Z'], f['weight']
    outputs = {}
    for seed in SEEDS:
        result = transfer_with_fixed_decoder(encoder, x, start, end, weight, *_streams(seed))
        path = output/f'Diag-2-s{seed}.h5ad'
        outputs[str(seed)] = _write_checked(path, result, encoder, 'E9.5', stage.barcodes[rows])
        print(f'Frozen {path.name}', flush=True)
    if len({v['csr_sha256'] for v in outputs.values()}) != len(SEEDS):
        raise ValueError('Independent Diag-2 seeds produced duplicate expression')
    return dict(forecast=str(archive), forecast_sha256=checksum(archive),
                reference_rows_sha256=checksum(old/'E9.5_reference_rows.npy'), outputs=outputs, scored=False)


def run(data, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    encoder = EncoderDecoder.load()
    if checksum(BASELINE) != BASELINE_SHA:
        raise ValueError('Historical dynamics checksum differs')
    manifest = json.loads((data/'latents/manifest.json').read_text())
    with ExitStack() as stack, TemporaryDirectory(dir=output) as temp:
        observed, stages, records = zip(*(load_early(data, name, i, encoder, manifest, stack)
                                          for i, name in enumerate(NAMES)))
        rowfiles = [STAGE0/f'{name}_holdout_rows.npy' for name in NAMES]
        rows = [np.load(p, allow_pickle=False) for p in rowfiles]
        for stage, r in zip(stages, rows):
            np.testing.assert_array_equal(np.flatnonzero(stage.split != 'train'), r)
        source, truth = [_csr_holdout(a, r) for a, r in zip(observed, rows)]
        early = _early(encoder, load_checkpoint(BASELINE), stages[0], rows[0], source, truth, Path(temp))
        write_json(output/'early.json', early)
        diag = _diag2(encoder, stages[1], rows[1], truth, output)
        write_json(output/'manifest.json', dict(checkpoint=str(BASELINE), checkpoint_sha256=BASELINE_SHA,
                   decoder_id=encoder.model_id, holdout_row_sha256=dict(zip(NAMES, map(checksum, rowfiles))),
                   early_inputs=dict(zip(NAMES, records)), inference_seed=17, score_seed=0, output_seeds=SEEDS,
                   rng='SeedSequence(seed).spawn(2): systematic resampling, then transfer',
                   css_rule='each mode and seed reduces CSS by at least 10% relative to each control',
                   batch_size=64, positive_mode='sample', diag2=diag, early_passed=early['checks_passed']))
    if not early['checks_passed']:
        raise SystemExit('Early acceptance failed; see early.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=CODE/'data')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
