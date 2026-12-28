"""Freeze early models and score the fixed E10.5 three-batch experiment."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

import anndata as ad
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from encoder_decoder_v1 import EncoderDecoder
from .expression_transport import (ExpressionTransfer, systematic_resample_indices,
                                   transfer_with_fixed_decoder, write_transfer_h5ad)
from .full_gene_transport import transfer_to_h5ad
from .metrics.t1 import T1_WEIGHTS, UPSTREAM_REVISION
from .predict import predict
from .real_t1 import CODE, checksum, write_json
from .stage1 import STAGE0, early_splits
from .stage2 import SEEDS
from .stage4 import STAGE3, TABLE, read, verify
from .stage5_selection import BOUNDS, CROSS_ROUTE_MARGIN, ROUTE2_MARGIN
from .t1_baselines import _panel
from .train import load_checkpoint

OLD = CODE / 'runs/v0.7.0-real-abc-s17-r2'
EVIDENCE = CODE / 'runs/v0.8.0-t1-baselines/evidence'
S2 = CODE / 'runs/v0.8.3-stage2'
S4 = CODE / 'runs/astra-stage4-03'
PANEL = EVIDENCE / 'predictions/T1__val.genes.txt'
SOURCE_ROWS = OLD / 'E9.5_reference_rows.npy'
BATCHES = ('eval1', 'eval2', 'eval3')
THREADS = ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')


def rel(path):
    return str(path.relative_to(CODE))


def now():
    return datetime.now(timezone.utc).isoformat()


def publish(path, value):
    """Atomically publish a new JSON without replacing an earlier result."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / 'record'
        write_json(staged, value)
        os.link(staged, path)


def jobs():
    result = []
    def add(arm, seed=None, train=None, model=None, archived=None):
        name = arm + (f'-t{train}' if train is not None else '') + (f'-s{seed}' if seed is not None else '')
        result.append(dict(id=name, arm=arm, seed=seed, train_seed=train, model=model,
                           archived=rel(archived) if archived is not None else None))
    for arm, path in [('copy_last', EVIDENCE/'predictions/copy_last.h5ad'),
                      ('pseudobulk_shift', EVIDENCE/'predictions/pseudobulk_shift.h5ad'),
                      ('C_dynamics_decode', OLD/'C_dynamics_decode.h5ad'),
                      ('C_residual', EVIDENCE/'candidates/C_residual.h5ad')]:
        add(arm, archived=path)
    for arm in ('Diag-1','Diag-2'):
        for seed in SEEDS:
            add(arm, seed, model='3A-final-growth.pt' if arm == 'Diag-1' else None,
                archived=S2/f'Diag-2-s{seed}.h5ad' if arm == 'Diag-2' else None)
    for route in ('Route2-A','Route2-B','Route3'):
        for growth in ('zero','growth'):
            for train in ((31,53,79) if route == 'Route2-B' else (None,)):
                model = f'formal-{train}-{growth}.pt' if train else f'3A-final-{growth}.pt'
                for seed in SEEDS:
                    add(f'{route}-{growth}', seed, train, model)
    return result


def freeze(root):
    root.mkdir(exist_ok=True, parents=True)
    if (root/'freeze.json').exists():
        raise FileExistsError(root/'freeze.json')
    log = root/'pre-freeze-tests.log'
    if not log.read_text().rstrip().endswith('OK') or 'Ran ' not in log.read_text():
        raise ValueError('Run the regression suite before sealing')
    s3, r3 = read(STAGE3/'freeze.json'), read(STAGE3/'release/manifest.json')
    s4, r4 = read(S4/'freeze.json'), read(S4/'release.json')
    verify(STAGE3/'freeze.json', r3['freeze_sha256'])
    verify(S4/'freeze.json', r4['freeze_sha256'])
    assert all(s3['route2_eligible'][a] for a in ('3A-zero','3A-growth','3B-zero','3B-growth'))
    assert s4['all_passed'] and all(r4['route3_eligible'][a] for a in ('zero','growth'))
    verify(S4/TABLE, s4['fit']['sha256'])
    diag = read(S2/'manifest.json')
    assert diag['early_passed']
    panel = _panel(PANEL)
    np.testing.assert_array_equal(panel, EncoderDecoder.load().output_genes)
    files = [PANEL, SOURCE_ROWS, EVIDENCE/'E8.5_working_rows.npy', EVIDENCE/'predictions/reference_rows.npy',
             EVIDENCE/'predictions/previous_rows.npy', S4/TABLE, STAGE3/'freeze.json', STAGE3/'release/manifest.json',
             S4/'release.json', S4/'freeze.json', S2/'manifest.json', STAGE0/'manifest.json', OLD/'forecast.npz',
             OLD/'dynamics.pt', STAGE3/'3A-final/train-prototypes.npz']
    np.testing.assert_array_equal(np.load(SOURCE_ROWS), np.load(EVIDENCE/'predictions/reference_rows.npy'))
    np.testing.assert_array_equal(np.load(EVIDENCE/'E8.5_working_rows.npy'), np.load(EVIDENCE/'predictions/previous_rows.npy'))
    verify(SOURCE_ROWS, diag['diag2']['reference_rows_sha256'])
    for n, val in diag['early_inputs'].items():
        for path, key in [(CODE/f'data/{n}_RNA.h5ad','expression_sha256'),
                          (CODE/f'data/latents/{n}_latents.npz','latents_sha256')]:
            verify(path, val[key])
            files.append(path)
    files.extend([STAGE0/f'{n}_holdout_rows.npy' for n in ('E8.5','E9.5')])
    for m in r3['models']:
        path = STAGE3/'release'/m['file']
        verify(path, m['sha256'])
        files.append(path)
    for d in diag['diag2']['outputs'].values():
        verify(S2/d['file'], d['file_sha256'])
    configs = jobs()
    files.extend(CODE/j['archived'] for j in configs if j['archived'])
    files.extend(p for p in (CODE/'encoder_decoder_v1/model').iterdir() if p.is_file())
    files.extend([CODE/'encoder_decoder_v1/encoder_decoder.py', *[p for p in (CODE/'embryo_dynamics').rglob('*.py')
                  if p != CODE/'embryo_dynamics/__init__.py']])
    slices = []
    for b in BATCHES:
        for half in ('truth','ceiling'):
            path = EVIDENCE/b/f'{half}_rows.npy'
            arr = np.load(path,allow_pickle=False)
            if arr.shape != (1249,) or arr.min() < 0:
                raise ValueError('Unexpected E10.5 working rows')
            slices.append(arr)
            files.append(path)
    if len(np.unique(np.concatenate(slices))) != 7494:
        raise ValueError('Overlap in frozen E10.5 rows')
    target_sha = read(EVIDENCE/'checks.json')['input_stages']['E10.5']['source_sha256']
    payload = dict(stage=5, requested_release='0.8.6', sealed_utc=now(), jobs=configs, target_sha256=target_sha,
                   file_hashes={rel(p): checksum(p) for p in sorted(set(files))},
                   pre_freeze_tests_sha256=checksum(log), source_count=1706, target_per_half=1249,
                   unique_target_cells=7494, gene_count=len(panel), scoring_revision=UPSTREAM_REVISION,
                   scorer_seed=0, weights=T1_WEIGHTS, bounds=BOUNDS, route2_tie=ROUTE2_MARGIN,
                   cross_route_tie=CROSS_ROUTE_MARGIN, decisions=['A','A','A'], official_working_rows_confirmed=False,
                   route2_eligible=s3['route2_eligible'], route3_eligible=r4['route3_eligible'],
                   prototype=s3['prototype'], continuous=s3['continuous']['locked_motion'],
                   continuous_growth=s3['continuous']['locked_growth'], stage4_protocol=read(S4/'protocol.json'),
                   rng='SDE: spawn(3), uint64 child 0 torch seed, children 1/2 resample/transfer; others spawn(2)',
                   endpoint='E9.5 -> E10.5; fixed decoder sample or Route3 extrapolate H1=0.75; batch_size=64',
                   aggregation='t1.aggregate per forecast then batch means then equally weighted three-batch means',
                   composite='strictly higher total than both, all four means strictly better than worse baseline, inclusive bounds',
                   strict='all four metrics no worse than better baseline in all three batches',
                   attribution='all DES negative or no composite qualifiers; technical stage statistics and pre/post clipping DES')
    publish(root/'freeze.json',payload)
    publish(root/'seal.json',dict(sha256=checksum(root/'freeze.json'), written_utc=now()))
    print('Sealed:', len(configs), 'forecasts; no E10.5 expression opened', flush=True)


def locked(root):
    digest = verify(root/'freeze.json',read(root/'seal.json')['sha256'])
    f = read(root/'freeze.json')
    verify(root/'pre-freeze-tests.log',f['pre_freeze_tests_sha256'])
    for p,h in f['file_hashes'].items():
        verify(CODE/p,h)
    return f,digest


def streams(job):
    n = 3 if job['train_seed'] is not None else 2
    children = np.random.SeedSequence(job['seed']).spawn(n)
    inference = int(children[0].generate_state(1, dtype='uint64')[0]) if n == 3 else 17
    return inference, *(np.random.default_rng(s) for s in children[-2:])


def predictions(root):
    f, digest = locked(root)
    dest = root/'predictions'
    dest.mkdir(exist_ok=True)
    panel = _panel(PANEL)
    encoder = EncoderDecoder.load()
    stage = early_splits(CODE/'data/latents', STAGE0)[0][1]
    rows = np.load(SOURCE_ROWS)
    assert len(rows) == 1706 and (stage.split[rows] != 'train').all()
    bars = stage.barcodes[rows]
    ref = ad.read_h5ad(EVIDENCE/'predictions/copy_last.h5ad')
    np.testing.assert_array_equal(ref.var_names,panel)
    np.testing.assert_array_equal(ref.obs['E9.5_source_barcode'],bars)
    np.testing.assert_array_equal(ref.obs['source_row'],rows)
    x = ref.X.tocsr()
    np.testing.assert_allclose(encoder.encode(x,panel),stage.z[rows],atol=5e-5,rtol=2e-5)
    models = {}
    for job in f['jobs']:
        if job['archived']:
            continue
        name = job['id']
        record = dest/(name+'.json')
        path = dest/(name+'.h5ad')
        if record.exists():
            entry = read(record)
            if entry['seal'] != digest:
                raise ValueError('Forecast from another freeze')
            verify(path, entry['sha256'])
            continue
        model_file = job['model']
        if model_file not in models:
            models[model_file] = load_checkpoint(STAGE3/'release'/model_file)
        model = models[model_file]
        source = stage.snapshot(rows, model.type_vocab)
        inference, rr, rt = streams(job)
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            out = Path(tmp)/path.name
            if job['arm'].startswith('Route3'):
                idx, ess = transfer_to_h5ad(S4/TABLE, model, source, x, bars, panel, 2, 'extrapolate', out, job['seed'])
            else:
                end = predict(model,source,[2],seed=inference)[2]
                weights = end.weight.numpy()
                if job['arm'] == 'Diag-1':
                    idx = systematic_resample_indices(weights,len(rows),rr)
                    w = weights / weights.sum()
                    result = ExpressionTransfer(x[idx],idx,float(1/(w@w)))
                else:
                    result = transfer_with_fixed_decoder(encoder,x,stage.z[rows],end.z.numpy(),weights,rr,rt)
                idx, ess = result.source_indices, result.pre_resample_ess
                write_transfer_h5ad(out,result,panel,bars,'E9.5')
            checked = ad.read_h5ad(out,backed='r')
            try:
                assert checked.shape == (1706,32285)
                np.testing.assert_array_equal(checked.var_names,panel)
                np.testing.assert_array_equal(checked.obs['E9.5_source_barcode'],bars[idx])
                np.testing.assert_array_equal(checked.obs['source_particle_index'],idx)
            finally:
                checked.file.close()
            # A crash between publishing the H5AD and its receipt is safe to replay.
            if path.exists():
                verify(path,checksum(out))
            else:
                os.link(out,path)
            from hashlib import sha256
            publish(record,dict(seal=digest, sha256=checksum(path), ancestor_hash=sha256(idx.tobytes()).hexdigest(),
                                ess=ess, distinct_sources=len(np.unique(idx)), job=job, inference_seed=inference))
        print('Generated',name,flush=True)
    for seed in SEEDS:
        for growth in ('zero','growth'):
            names = [f'Route2-A-{growth}-s{seed}', f'Route3-{growth}-s{seed}']
            if growth == 'growth':
                names.append(f'Diag-1-s{seed}')
            if len({read(dest/(n+'.json'))['ancestor_hash'] for n in names}) != 1:
                raise ValueError('Paired UOT branches chose different ancestors')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['freeze','generate','score','report','run'])
    parser.add_argument('--output',type=Path,default=CODE/'runs/v0.9.0-eval')
    args = parser.parse_args()
    if any(os.getenv(k) != '1' for k in THREADS):
        parser.error('Set VECLIB_MAXIMUM_THREADS, OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1')
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for action in (['freeze','generate','score','report'] if args.action == 'run' else [args.action]):
            if action == 'freeze':
                freeze(args.output)
            elif action == 'generate':
                predictions(args.output)
            else:
                from .stage5_score import score, report
                (score if action == 'score' else report)(args.output)


if __name__ == '__main__':
    main()
