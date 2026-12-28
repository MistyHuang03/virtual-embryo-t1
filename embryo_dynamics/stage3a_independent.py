"""Screen the preregistered within-type 3A checkpoints on the sealed early split."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
import shutil
import sys

import numpy as np
import torch

from .expression_transport import systematic_resample_indices
from .full_gene_transport import geometry_id
from .predict import predict
from .real_t1 import CODE, checksum, write_json
from .stage1 import STAGE0
from .stage2 import _streams
from .stage3 import LatentGate, inputs
from .stage3_expression import check_expression, run as score_expression
from .train import FitConfig, load_checkpoint, save_checkpoint


ROOT = CODE / 'runs/v0.8.7-stage3a-independent'
OLD = CODE / 'runs/astra-stage3-01'
ARMS = ('zero', 'growth')
PROTOCOL_SHA = '12c9813e9305e2120494e1af717202558f9d7d4cbac665cd2a1889ba3fa8f82e'


def read(path):
    return json.loads(path.read_text())


def verify(path, expected):
    if checksum(path) != expected:
        raise ValueError(f'Checksum mismatch: {path}')


def protocol():
    path = ROOT / 'protocol.json'
    verify(path, PROTOCOL_SHA)
    return read(path)


def latent_checks(metric, arm, early):
    bounds = early['latent_and_direction']
    cos = metric['cosines']
    low, high = bounds['variance_ratio_closed']
    return dict(variance=low <= metric['variance_ratio'] <= high,
                sw_below_copy=metric['sw'] < metric['copy_sw'],
                positive_cosines=(sorted(cos) == early['measured_types'] and all(v > 0 for v in cos.values())),
                min_cosine=min(cos.values()) >= bounds['min_cosine_at_least'][arm],
                blood=cos['Blood'] >= bounds['blood_cosine_at_least'],
                sw_ceiling=metric['sw'] <= bounds['sw_at_most'][arm])


def freeze_pair(folder, point, p):
    folder.mkdir()
    locks = {}
    for arm in ARMS:
        cfg = FitConfig(**p['inherited_config'][arm])
        model = load_checkpoint(OLD / 'release' / f'3A-final-{arm}.pt')
        if (model.config != cfg or model.motion.cfg != cfg
                or geometry_id(model.motion) != p['legacy_geometry_id']
                or (cfg.uot_growth, cfg.uot_alpha, cfg.seed, cfg.prototype_count,
                    cfg.latent_scale_mode, cfg.uot_eta_new) != ((arm == 'growth'), .75, 17, 512, 'isotropic', .25)):
            raise ValueError(f'Different historical 3A configuration: {arm}')
        cfg = replace(cfg, uot_epsilon=point['uot_epsilon'], uot_tau=point['uot_tau'],
                      uot_bandwidth=point['uot_bandwidth'], uot_within_type_kernel=True)
        model.motion.cfg = cfg
        model = replace(model, config=cfg)
        model.motion.solve(cfg.uot_epsilon, cfg.uot_tau)
        branch = folder / arm
        branch.mkdir()
        write_json(branch / 'config.json', asdict(cfg))
        checkpoint = branch / 'dynamics.pt'
        save_checkpoint(model, checkpoint)
        locks[arm] = dict(config_sha256=checksum(branch / 'config.json'),
                          checkpoint_sha256=checksum(checkpoint), geometry_id=geometry_id(model.motion))
    if (locks['zero']['geometry_id'] != locks['growth']['geometry_id']
            or locks['zero']['geometry_id'] == p['legacy_geometry_id']):
        raise ValueError('Expected paired within-type geometry')
    write_json(folder / 'weights.json', locks)
    return locks


def measure_arm(branch, lock, gate, source_rows, early):
    path = branch / 'dynamics.pt'
    verify(path, lock['checkpoint_sha256'])
    verify(branch / 'config.json', lock['config_sha256'])
    model = load_checkpoint(path)
    if (model.motion.cfg != model.config or asdict(model.config) != read(branch / 'config.json')
            or geometry_id(model.motion) != lock['geometry_id']):
        raise ValueError('Reloaded checkpoint does not match the fixed configuration')
    pred = predict(model, gate.x, [1], mode=early['mode'], seed=early['predict_seed'])[1]
    metric = gate.measure(pred)
    checks = latent_checks(metric, branch.name, early)
    idx = systematic_resample_indices(pred.weight.numpy(), len(source_rows), _streams(early['output_seed'])[0])
    rows = source_rows[idx]
    np.save(branch / 'source_rows.npy', rows)
    old = early['historical_reference'][branch.name]
    return dict(**lock, latent=metric, checks=checks, failed=[k for k, v in checks.items() if not v],
                worst_type=min(metric['cosines'], key=metric['cosines'].get),
                min_cosine_gain=min(metric['cosines'].values()) - min(old['cosines'].values()),
                sw_change=metric['sw'] - old['sw'], source_indices_sha256=sha256(idx.tobytes()).hexdigest(),
                source_rows_sha256=checksum(branch / 'source_rows.npy'))


def screen():
    p = protocol()
    for name, digest in p['reference_files_sha256'].items():
        verify(CODE / name, digest)
    _, held, records = inputs(CODE / 'data')
    if records != p['split']:
        raise ValueError('Wrong early split')
    gate = LatentGate(held)
    rows = np.load(STAGE0 / 'E8.5_holdout_rows.npy')
    out = ROOT / 'grid'
    out.mkdir()
    results = []
    for point in p['grid']:
        folder = out / point['id']
        locks = freeze_pair(folder, point, p)
        arms = {a: measure_arm(folder / a, locks[a], gate, rows, p['early']) for a in ARMS}
        result = dict(**point, arms=arms, expression_required=all(not a['failed'] for a in arms.values()))
        write_json(folder / 'latent.json', result)
        results.append(result)
        print(point['id'], {a: r['failed'] for a, r in arms.items()}, flush=True)
    write_json(ROOT / 'latent-grid.json', dict(protocol_sha256=PROTOCOL_SHA, grid=results))


def replay(p, grid):
    """Verify both archived controls and every candidate, including ordered original source rows."""
    for name, digest in p['reference_files_sha256'].items():
        verify(CODE / name, digest)
    if [{k: row[k] for k in point} for row, point in zip(grid, p['grid'])] != p['grid'] or len(grid) != 16:
        raise ValueError('Grid differs from preregistration')
    _, held, records = inputs(CODE / 'data')
    if records != p['split']:
        raise ValueError('Holdout differs from preregistration')
    gate = LatentGate(held)
    rows = np.load(STAGE0 / 'E8.5_holdout_rows.npy')
    old_models = {}
    releases = {r['file']: r for r in read(OLD / 'release/manifest.json')['models']}
    for arm in ARMS:
        name = f'3A-final-{arm}.pt'
        entry = releases[name]
        verify(OLD / 'release' / name, entry['sha256'])
        verify(OLD / entry['source'], entry['source_sha256'])
        old_models[arm] = model = load_checkpoint(OLD / 'release' / name)
        pred = predict(model, gate.x, [1], seed=17, mode='e85_to_e95_eval')[1]
        if (gate.measure(pred) != p['early']['historical_reference'][arm]
                or geometry_id(model.motion) != p['legacy_geometry_id']):
            raise ValueError(f'Legacy {arm} replay differs')
    evidence = {}
    for row in grid:
        folder = ROOT / 'grid' / row['id']
        if row != read(folder / 'latent.json'):
            raise ValueError(f'Latent results differ: {folder}')
        locks = read(folder / 'weights.json')
        expected_expression = True
        evidence[row['id']] = {}
        for arm in ARMS:
            branch, result = folder / arm, row['arms'][arm]
            old = old_models[arm]
            cfg = replace(old.config, uot_epsilon=row['uot_epsilon'], uot_tau=row['uot_tau'],
                          uot_bandwidth=row['uot_bandwidth'], uot_within_type_kernel=True)
            for name, key in [('dynamics.pt', 'checkpoint_sha256'), ('config.json', 'config_sha256')]:
                verify(branch / name, locks[arm][key])
            model = load_checkpoint(branch / 'dynamics.pt')
            if (model.config != cfg or model.motion.cfg != cfg or asdict(cfg) != read(branch / 'config.json')
                    or geometry_id(model.motion) != locks[arm]['geometry_id']
                    or any(result[k] != v for k, v in locks[arm].items())):
                raise ValueError(f'Wrong checkpoint or geometry: {branch}')
            for key in ('centers0', 'centers1', 'mass0', 'mass1', 'labels0', 'labels1', 'median_nn'):
                torch.testing.assert_close(getattr(model.motion, key), getattr(old.motion, key), atol=0, rtol=0)
            for key, v in model.motion.type_readout.state_dict().items():
                torch.testing.assert_close(v, old.motion.type_readout.state_dict()[key], atol=0, rtol=0)
            for key in ('latent_mean', 'latent_scale'):
                torch.testing.assert_close(getattr(model, key), getattr(old, key), atol=0, rtol=0)
            pred = predict(model, gate.x, [1], seed=17, mode='e85_to_e95_eval')[1]
            metric = gate.measure(pred)
            checks = latent_checks(metric, arm, p['early'])
            if (metric != result['latent'] or checks != result['checks']
                    or [k for k, v in checks.items() if not v] != result['failed']):
                raise ValueError(f'Raw metrics or gates differ: {branch}')
            expected_expression &= all(checks.values())
            idx = systematic_resample_indices(pred.weight.numpy(), len(rows), _streams(17)[0])
            if sha256(idx.tobytes()).hexdigest() != result['source_indices_sha256']:
                raise ValueError(f'Source indices differ: {branch}')
            verify(branch / 'source_rows.npy', result['source_rows_sha256'])
            np.testing.assert_array_equal(np.load(branch / 'source_rows.npy'), rows[idx])
            evidence[row['id']][arm] = dict(**locks[arm], source_indices_sha256=result['source_indices_sha256'],
                                            source_rows_sha256=result['source_rows_sha256'], replay_exact=True)
        if expected_expression != row['expression_required']:
            raise ValueError(f'Expression decision differs: {folder}')
    return evidence


def selection_key(row):
    pair = list(row['arms'].values())
    return (max(r['latent']['sw'] for r in pair), -min(min(r['latent']['cosines'].values()) for r in pair),
            sum(r['expression']['scores']['mmd_u'] for r in pair) / len(pair))


def qualify():
    p = protocol()
    latent = read(ROOT / 'latent-grid.json')
    if latent['protocol_sha256'] != PROTOCOL_SHA:
        raise ValueError('Unknown screen protocol')
    grid = latent['grid']
    evidence = replay(p, grid)
    needed = [row for row in grid if row['expression_required']]
    out = ROOT / 'expression'
    if needed:
        arms = [ROOT / 'grid' / row['id'] / a for row in needed for a in ARMS]
        score_expression(CODE / 'data', arms, out, renormalize_target_sum=p['expression']['renormalize_target_sum'])
        if read(out / 'controls.json') != p['expression']['controls']:
            raise ValueError('Frozen CP10K expression controls differ')
    for row in grid:
        row['qualified'] = row['expression_required']
        for arm, result in row['arms'].items():
            result['expression'] = None
            if not row['expression_required']:
                continue
            expr = read(out / (row['id'] + '-' + arm + '.json'))
            controls = p['expression']['controls']
            checks = check_expression(expr['scores'], expr['css_controls'], controls['copy'], controls['truth_rate'])
            if (expr['checkpoint_sha256'] != result['checkpoint_sha256']
                    or expr['source_indices_sha256'] != result['source_indices_sha256']
                    or set(checks) != set(p['expression']['six_checks']) or checks != expr['checks']
                    or expr['passed'] != all(checks.values()) or not 0 <= expr['max_sum_error'] < 1):
                raise ValueError(f'Inconsistent paired expression output: {row["id"]} {arm}')
            result['expression'] = expr
            result['failed'].extend(k for k, v in checks.items() if not v)
            row['qualified'] &= expr['passed']
    pool = sorted((row for row in grid if row['qualified']), key=selection_key)
    if len(pool) > 1 and selection_key(pool[0]) == selection_key(pool[1]):
        raise ValueError('Unresolved exact tie on all preregistered criteria')
    winner = pool[0]['id'] if pool else None
    if winner:
        release = ROOT / 'release'
        release.mkdir()
        for arm in ARMS:
            path = release / f'3A-v2-{arm}.pt'
            shutil.copyfile(ROOT / 'grid' / winner / arm / 'dynamics.pt', path)
            verify(path, evidence[winner][arm]['checkpoint_sha256'])
        write_json(release / 'manifest.json', dict(id=winner, arms=evidence[winner], protocol_sha256=PROTOCOL_SHA))
    write_json(ROOT / 'qualification.json', dict(protocol_sha256=PROTOCOL_SHA,
               latent_grid_sha256=checksum(ROOT / 'latent-grid.json'), grid=grid, expression_pairs=len(needed),
               qualified=[r['id'] for r in pool], winner=winner))
    write_json(ROOT / 'verification.json', dict(protocol_sha256=PROTOCOL_SHA, historical_zero_growth_replay_exact=True,
               historical_geometry_id=p['legacy_geometry_id'], references_verified=p['reference_files_sha256'],
               split=p['split'], qualification_sha256=checksum(ROOT / 'qualification.json'), branches=evidence,
               expression_controls=p['expression']['controls'], expression_pairs_scored=len(needed),
               runtime=dict(executable=sys.executable, python=sys.version, torch=torch.__version__, numpy=np.__version__,
                            bytecode_disabled=sys.dont_write_bytecode, torch_threads=torch.get_num_threads(),
                            torch_interop_threads=torch.get_num_interop_threads(),
                            env={k: os.environ.get(k) for k in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS',
                                 'OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')})))
    print(f'{len(grid)} pairs verified; {len(needed)} expression pairs; winner={winner}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['screen', 'qualify'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.action == 'screen':
        screen()
    else:
        qualify()
