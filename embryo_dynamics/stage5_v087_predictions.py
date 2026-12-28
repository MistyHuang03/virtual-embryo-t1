"""Generate paired forecasts and close the complete, target-free prediction manifest."""
import hashlib
from pathlib import Path
import tempfile

import anndata as ad
import numpy as np
from scipy import sparse

from encoder_decoder_v1 import EncoderDecoder
from .expression_transport import (_project_row, systematic_resample_indices, transfer_with_fixed_decoder,
                                   write_transfer_h5ad)
from .predict import predict
from .real_t1 import CODE, checksum
from .stage1 import STAGE0, early_splits
from .stage4 import read, verify
from .stage5 import EVIDENCE, PANEL, SOURCE_ROWS, publish, streams
from .stage5_v087_protocol import CP10K, fingerprint, locked, require
from .stage5_v087_selection import B0, CP, REFERENCE
from .t1_baselines import _panel
from .train import load_checkpoint


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def latent_variance(z):
    require(z.ndim == 2 and z.shape[1] == 30 and len(z) > 1 and np.isfinite(z).all(),
            'Expected finite raw 30-dimensional coordinates')
    return float(np.var(z, axis=0, dtype=np.float64).sum())


def source_data(f):
    panel = _panel(PANEL)
    decoder = EncoderDecoder.load()
    np.testing.assert_array_equal(decoder.output_genes, panel)
    stage = early_splits(CODE / 'data/latents', STAGE0)[0][1]
    rows = np.load(SOURCE_ROWS, allow_pickle=False)
    require(rows.dtype.kind in 'iu' and rows.shape == (f['source_count'],) and len(panel) == f['gene_count']
            and rows.min() >= 0 and rows.max() < len(stage.split) and len(set(rows)) == len(rows)
            and (stage.split[rows] != 'train').all(), 'Wrong ordered E9.5 source rows')
    ref = ad.read_h5ad(EVIDENCE / 'predictions/copy_last.h5ad')
    np.testing.assert_array_equal(ref.var_names, panel)
    np.testing.assert_array_equal(ref.obs['source_row'], rows)
    np.testing.assert_array_equal(ref.obs['E9.5_source_barcode'], stage.barcodes[rows])
    x = ref.X.tocsr()
    np.testing.assert_allclose(decoder.encode(x, panel), stage.z[rows], atol=5e-5, rtol=2e-5)
    return decoder, stage, rows, x, panel


def inspect_h5ad(path, panel, bars, rows, cp, *, expected_idx=None, paired_archive=None, all_rows_cp=False):
    """Check the persisted matrix, and for the ablation independently project the archived draws."""
    obj = ad.read_h5ad(path, backed='r')
    old = None
    try:
        require(obj.shape == (len(rows), len(panel)), f'Wrong forecast shape: {path}')
        np.testing.assert_array_equal(obj.var_names, panel)
        if 'source_particle_index' in obj.obs:
            idx = np.asarray(obj.obs['source_particle_index'])
            require(idx.dtype.kind in 'iu' and idx.min() >= 0 and idx.max() < len(rows), 'Invalid ancestry')
        else:
            require(expected_idx is None and cp is None, 'Missing particle indices')
            np.testing.assert_array_equal(obj.obs['source_row'], rows)
            idx = np.arange(len(rows))
        if expected_idx is not None:
            np.testing.assert_array_equal(idx, expected_idx)
        np.testing.assert_array_equal(obj.obs['E9.5_source_barcode'], bars[idx])
        if paired_archive is not None:
            old = ad.read_h5ad(paired_archive, backed='r')
            np.testing.assert_array_equal(old.var_names, panel)
            np.testing.assert_array_equal(old.obs['source_particle_index'], idx)
            np.testing.assert_array_equal(old.obs['E9.5_source_barcode'], bars[idx])
        totals = []
        for start in range(0, len(rows), 64):
            block = obj.X[start:start+64]
            if old is not None:
                exact = old.X[start:start+64].toarray()
                for row in exact:
                    _project_row(row, CP10K)
                actual = block.toarray()
                np.testing.assert_array_equal(actual > 0, exact > 0)
                np.testing.assert_allclose(actual, exact, rtol=2e-6, atol=1e-7)
            x = block.astype(np.float64)
            values = x.data if sparse.issparse(x) else x
            require(np.isfinite(values).all() and (values >= 0).all(), 'Invalid forecast expression')
            converted = x.expm1() if sparse.issparse(x) else np.expm1(x)
            totals.extend(np.asarray(converted.sum(axis=1)).ravel())
        require(np.isfinite(totals).all(), 'Nonfinite expression row sum')
        if all_rows_cp and cp is not None:
            require(np.all(np.abs(np.asarray(totals) - cp) < 1.), 'CP10K forecast failed individual row sums')
        median = float(np.median(totals))
        if cp is not None:
            require(abs(median - cp) < 1,
                    'CP10K forecast failed row-sum check')
        return dict(median_expm1_sum=median, ancestor_hash=array_hash(idx.astype('int64')))
    finally:
        if old is not None:
            old.file.close()
        obj.file.close()


def bundle(root, j):
    return root / 'predictions' / j['id']


def forecast_path(root, j):
    return CODE / j['archived'] if j['archived'] else bundle(root, j) / 'prediction.h5ad'


def receipt(root, f, seal, j):
    entry = read(bundle(root, j) / 'receipt.json')
    require(entry['job'] == j and entry['seal'] == seal, 'Forecast receipt from another design')
    if j['archived']:
        require(entry['sha256'] == f['file_hashes'][j['archived']], 'Archived forecast receipt mismatch')
    else:
        verify(forecast_path(root, j), entry['sha256'])
    require(np.isfinite(entry['median_expm1_sum']) and
            (j['renormalize_target_sum'] is None or abs(entry['median_expm1_sum'] - CP10K) < 1),
            'Invalid expression diagnostic')
    if j['model']:
        require(np.isfinite(entry['latent_variance']) and entry['latent_variance'] >= 0
                and entry['inference_seed'] == (j['seed'] if j['arm'] == REFERENCE else streams(j)[0]),
                'Invalid latent diagnostic or inference seed')
    proof = entry.pop('receipt_sha256')
    require(fingerprint(entry) == proof, 'Forecast receipt checksum mismatch')
    return entry


def inventory(root, f, seal):
    entries = {}
    files = {}
    for j in f['jobs']:
        entries[j['id']] = receipt(root, f, seal, j)
        files[j['id']] = checksum(bundle(root, j) / 'receipt.json')
    for j in f['jobs']:
        if j['arm'] == CP:
            cp = entries[j['id']]
            original = entries[f"{B0}-t{j['train_seed']}-s{j['seed']}"]
            require(all(cp[k] == original[k] for k in ('inference_seed', 'ancestor_hash', 'latent_hash',
                                                       'latent_variance')), 'CP10K trajectory pairing failed')
    return entries, dict(seal=seal, receipts=files)


def ready(root, f, seal):
    # This file is published only after all persisted forecasts and all nine pairs were checked.
    manifest = read(root / 'predictions-ready.json')
    entries, current = inventory(root, f, seal)
    require(current == manifest, 'Prediction inventory has changed')
    return entries, checksum(root / 'predictions-ready.json')


def generate(root, early_root=None):
    f, seal = locked(root, early_root)
    generate_forecasts(root, f, seal)


def generate_forecasts(root, f, seal, *, endpoint=None, check_pairs=None):
    if (root / 'predictions-ready.json').exists() or (root / 'target-access.json').exists():
        entries, _ = ready(root, f, seal)
        if check_pairs:
            check_pairs(f, entries)
        return
    decoder, stage, rows, x, panel = source_data(f)
    bars = stage.barcodes[rows]
    dest = root / 'predictions'
    dest.mkdir(exist_ok=True)
    by_id = {j['id']: j for j in f['jobs']}
    models = {}
    for j in f['jobs']:
        final = bundle(root, j)
        if final.exists():
            receipt(root, f, seal, j)
            continue
        with tempfile.TemporaryDirectory(dir=dest, prefix='.stage5-tmp-') as tmp:
            work = Path(tmp) / 'bundle'
            work.mkdir()
            path = CODE / j['archived'] if j['archived'] else work / 'prediction.h5ad'
            idx = paired = None
            diag = dict(latent_variance=None, latent_hash=None, inference_seed=None)
            if j['model']:
                model_path = CODE / j['model']
                if model_path not in models:
                    models[model_path] = load_checkpoint(model_path)
                model = models[model_path]
                source = stage.snapshot(rows, model.type_vocab)
                inference, rr, rt = streams(j)
                if j['arm'] == REFERENCE:
                    # Historical full_gene_transport passes the output seed to the prototype jump.
                    inference = j['seed']
                if endpoint and j.get('calibration'):
                    pred, extra = endpoint(f, j, model, source, inference)
                    diag.update(extra)
                else:
                    pred = predict(model, source, [2], seed=inference,
                                   extrapolate_alpha=j['extrapolate_alpha'] or 1.)[2]
                z = pred.z.numpy()
                diag.update(latent_variance=latent_variance(z), latent_hash=array_hash(z), inference_seed=inference)
                if endpoint:
                    weights = pred.weight.numpy()
                    diag['weight_hash'] = array_hash(weights)
                    idx = systematic_resample_indices(weights, len(rows), streams(j)[1])
                if not j['archived']:
                    result = transfer_with_fixed_decoder(decoder, x, stage.z[rows], z, pred.weight.numpy(), rr, rt,
                                                         renormalize_target_sum=j['renormalize_target_sum'])
                    if idx is not None:
                        np.testing.assert_array_equal(result.source_indices, idx)
                    idx = result.source_indices
                    write_transfer_h5ad(path, result, panel, bars, 'E9.5')
                    del result
                    if j['arm'] == CP:
                        control = by_id[f"{B0}-t{j['train_seed']}-s{j['seed']}"]
                        paired = forecast_path(root, control)
            diag.update(inspect_h5ad(path, panel, bars, rows, j['renormalize_target_sum'],
                                     expected_idx=idx, paired_archive=paired, all_rows_cp=endpoint is not None))
            if j['archived'] and j['model']:
                require(diag['ancestor_hash'] == read(path.with_suffix('.json'))['ancestor_hash'],
                        'Archived ancestry differs from original receipt')
            digest = verify(path, f['file_hashes'][j['archived']]) if j['archived'] else checksum(path)
            record = dict(job=j, seal=seal, sha256=digest, **diag)
            publish(work / 'receipt.json', dict(record, receipt_sha256=fingerprint(record)))
            # The H5AD and its receipt become visible together, even across a process crash.
            work.rename(final)
        print('Verified forecast', j['id'], flush=True)
    entries, manifest = inventory(root, f, seal)
    if check_pairs:
        check_pairs(f, entries)
    publish(root / 'predictions-ready.json', manifest)
