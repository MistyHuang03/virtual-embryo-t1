"""Reproduce the v0.8.7 early gates on the sealed E8.5 and E9.5 splits."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from .real_t1 import CODE, checksum, write_json
from .stage3 import inputs, LatentGate, save_arm, train_expression_target, fit_growth_branch
from .stage3_expression import run as score_expression
from .train import fit, FitConfig


OLD = CODE / 'runs/astra-stage3-01'
SEEDS = (31, 53, 79)
TARGET = 10000.
BRANCHES = ('zero', 'growth')


def read(path):
    return json.loads(path.read_text())


def task1(output):
    release = OLD / 'release'
    files = {r['file']: r['sha256'] for r in read(release / 'manifest.json')['models']}
    paths = [release / f'formal-{seed}-growth.pt' for seed in SEEDS]
    for path in paths:
        if checksum(path) != files[path.name]:
            raise ValueError(f'Archived checkpoint differs from release manifest: {path}')
    folder = output / 'task1'
    if not folder.exists():
        score_expression(CODE / 'data', paths, folder, renormalize_target_sum=TARGET)
    controls = read(folder / 'controls.json')
    if (controls['output_seed'], controls['score_seed'], controls['renormalize_target_sum']) != (17, 0, TARGET):
        raise ValueError('Wrong early evaluation protocol')
    verified = {}
    for seed, path in zip(SEEDS, paths):
        result = read(folder / (path.stem + '.json'))
        old = read(OLD / f'expression-{seed}' / (path.stem + '.json'))
        verified[seed] = {
            'checkpoint': result['checkpoint_sha256'] == files[path.name],
            'paired_sources': result['source_indices_sha256'] == old['source_indices_sha256'],
            'paired_controls': result['css_controls'] == old['css_controls'],
            'same_detection_rate': result['scores']['nonzero_fraction'] == old['scores']['nonzero_fraction'],
            'six_expression_gates': len(result['checks']) == 6 and all(result['checks'].values()),
            'cp10k': abs(result['median_expm1_sum'] - TARGET) < 1,
        }
    write_json(output / 'task1-verification.json', verified)
    if not all(all(v.values()) for v in verified.values()):
        raise RuntimeError('Frozen growth regression failed; see task1-verification.json')


def configuration(eps, lr, weight=0., seed=17):
    return FitConfig(
        drift='type_dissipative', latent_scale_mode='isotropic', proxy_mode='uot_progenitor',
        prototype_count=512, uot_epsilon=4., uot_tau=2., uot_init_seed=17, uot_eta_new=.25,
        hidden_dim=64, batch_size=256, balance_types=True, kernel_scale_mode='radius',
        normalize_sinkhorn_by_dim=True, sinkhorn_epsilon=eps, sinkhorn_iterations=48, diffusion=.005,
        warmup_steps=300, joint_steps=400, joint_strength=1., dissipative_kappa=.05, proxy_strength=.1,
        source_type_first_day=True, learning_rate=lr, lr_schedule='cosine', expr_mean_loss_weight=weight,
        seed=seed)


def fit_pair(cfg, train, gate, folder, expression_target=None):
    if (folder / 'audit.json').is_file():
        audit = read(folder / 'audit.json')
        for arm in BRANCHES:
            path = folder / arm
            if (FitConfig(**read(path / 'config.json')) != cfg
                    or checksum(path / 'dynamics.pt') != audit['arms'][arm]['checkpoint_sha256']):
                raise ValueError(f'Cannot resume from a different model in {path}')
        return audit
    folder.mkdir(parents=True, exist_ok=False)
    shared = torch.isin(torch.arange(len(train[0].type_vocab)), train[0].cell_type.unique())
    shared &= torch.isin(torch.arange(len(shared)), train[1].cell_type.unique())
    if shared.sum() != 12:
        raise ValueError('Expected 12 shared training types')
    initial = {}
    def record_start(step, model):
        if step == 0:
            initial['v'] = model.motion.velocity.detach().clone()
    model = fit(train, cfg, on_checkpoint=record_start, expression_target=expression_target)
    joint = model.history['objective'][cfg.warmup_steps:]
    first, last = map(float, [np.mean(joint[:50]), np.mean(joint[-50:])])
    summary = dict(joint_first50=first, joint_last50=last, objective_decreased=last < first, arms={})
    for arm in BRANCHES:
        if arm == 'growth':
            model, gc = fit_growth_branch(model, train, cfg.seed, min(3e-4, .25 * cfg.learning_rate))
            write_json(folder / 'growth-config.json', gc)
        path = folder / arm
        metric = save_arm(path, model, gate, 'extrapolate', {'selected': True})['selected']
        if cfg.freeze_dissipative_factor:
            cosines = metric['cosines']
            metric['passed'] = (len(cosines) == 11 and min(cosines.values()) >= .50
                                and .85 <= metric['variance_ratio'] <= 1.15
                                and metric['sw'] < metric['copy_sw'])
            write_json(path / 'latent.json', {'selected': metric})
        motion = model.motion
        v0 = initial['v'][shared]
        delta = ((motion.velocity[shared] - v0).norm(dim=1) / v0.norm(dim=1).clamp_min(1e-6)).numpy()
        matrix = motion.matrix()
        eigenvalues = torch.linalg.eigvalsh(.5 * (matrix + matrix.T))
        if cfg.freeze_dissipative_factor:
            expected = eigenvalues.new_full(eigenvalues.shape, -cfg.dissipative_kappa)
            if (torch.count_nonzero(motion.factor).item() or motion.factor.requires_grad
                    or not torch.allclose(eigenvalues, expected, rtol=0, atol=1e-8)):
                raise ValueError(f'Frozen factor invariant failed for {arm}')
        vocab = model.type_vocab
        summary['arms'][arm] = dict(latent=metric,
            median_shared_vel_rel_change=float(np.median(delta)), max_shared_vel_rel_change=float(max(delta)),
            shared_vel_rel_change=dict(zip(np.asarray(vocab)[shared.numpy()], delta.tolist())),
            min_symmetric_eigenvalue=float(eigenvalues.min()), max_symmetric_eigenvalue=float(eigenvalues.max()),
            progenitors={vocab[k]: vocab[int(motion.neighbor[k])] for k in torch.where(motion.new_type)[0]},
            checkpoint_sha256=checksum(path / 'dynamics.pt'))
    write_json(folder / 'audit.json', summary)
    return summary


def screen(output, revised=False):
    if revised:
        prior = CODE / 'runs/v0.8.7-stage3'
        verified = read(prior / 'task1-verification.json')
        if set(verified) != {str(seed) for seed in SEEDS} or not all(
                checks and all(checks.values()) for checks in verified.values()):
            raise ValueError('Missing prior task 1 acceptance')
        write_json(output / 'task1-reference.json', {
            'source': str(prior / 'task1-verification.json'),
            'sha256': checksum(prior / 'task1-verification.json')})
    else:
        task1(output)
    train, held, records = inputs(CODE / 'data')
    gate = LatentGate(held)
    write_json(output / 'early-inputs.json', records)
    grid = []
    for eps, rates in [(6., (1e-4, 3e-4, 1e-3)), (8., (1e-4, 3e-4))]:
        for lr in rates:
            name = f'eps{int(eps)}-lr{lr:g}'
            cfg = replace(configuration(eps, lr), freeze_dissipative_factor=revised)
            audit = fit_pair(cfg, train, gate, output / name)
            metrics = [audit['arms'][arm]['latent'] for arm in BRANCHES]
            row = dict(name=name, epsilon=eps, lr=lr, eligible=all(m['passed'] for m in metrics),
                       substantive=audit['arms']['zero']['median_shared_vel_rel_change'] >= .05
                       and audit['objective_decreased'],
                       contraction_only=all(m['sw'] < m['copy_sw'] and (min(m['cosines'].values()) >= .50 if revised
                                                 else min(m['cosines'].values()) > 0)
                                            and m['variance_ratio'] <= 1.15 for m in metrics)
                       and any(m['variance_ratio'] < .85 for m in metrics),
                       worst_sw=max(m['sw'] for m in metrics),
                       worst_cos=min(min(m['cosines'].values()) for m in metrics))
            print(row, flush=True)
            grid.append(row)
        eligible = [r for r in grid if r['eligible']]
        if eligible:
            best = min(eligible, key=lambda r: (not r['substantive'], r['worst_sw'], -r['worst_cos']))
            break
        best = None
        if not any(r['lr'] in (1e-4, 3e-4) and r['contraction_only'] for r in grid):
            break
    write_json(output / 'lr-selection.json', dict(grid=grid, selected=best))
    if best is None:
        raise SystemExit('Stop: no eligible learning rate under the prespecified fallback rule.')


def source_type_trial(output):
    """One prespecified comparison to the prior epsilon=8, lr=1e-4 pair."""
    prior = CODE / 'runs/v0.8.7-stage3'
    name = 'eps8-lr0.0001'
    baseline = prior / name
    base = configuration(8., .0001)
    cfg = replace(base, train_with_source_type=True)
    train, held, records = inputs(CODE / 'data')
    controls = read(baseline / 'audit.json')['arms']
    if records != read(prior / 'early-inputs.json'):
        raise ValueError('Control and trial require identical early splits')
    for arm in BRANCHES:
        path = baseline / arm
        if FitConfig(**read(path / 'config.json')) != base or checksum(path / 'dynamics.pt') != controls[arm]['checkpoint_sha256']:
            raise ValueError(f'Archived {arm} differs from the paired control')
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(control=str(baseline.relative_to(CODE)), control_audit_sha256=checksum(baseline / 'audit.json'),
                    config=asdict(cfg), growth=read(baseline / 'growth-config.json'), early_inputs=records,
                    predicted_and_output_seed=17, score_seed=0, renormalize_target_sum=TARGET,
                    eligibility='Both branches: variance ratio in [0.85, 1.15], SW2 below copy, 11 positive cosines',
                    if_failed='Stop training and diagnose variance on E8.5/E9.5 train rows only')
    lock = output / 'protocol.json'
    if lock.exists():
        if read(lock) != protocol:
            raise ValueError('New run directory required for a different protocol')
    else:
        write_json(lock, protocol)
    audit = fit_pair(cfg, train, LatentGate(held), output / name)
    if read(output / name / 'growth-config.json') != protocol['growth']:
        raise ValueError('Growth configuration differs from the paired control')
    eligible = all(audit['arms'][a]['latent']['passed'] for a in BRANCHES)
    choice = dict(name=name, epsilon=cfg.sinkhorn_epsilon, lr=cfg.learning_rate, eligible=eligible)
    write_json(output / 'lr-selection.json', dict(grid=[choice], selected=choice if eligible else None))
    if not eligible:
        raise SystemExit('Stop: fixed-source training did not pass the paired latent gates.')


def paired_expression(folders, output):
    if not output.exists():
        paths = [folder / arm for folder in folders for arm in BRANCHES]
        score_expression(CODE / 'data', paths, output, renormalize_target_sum=TARGET)
    controls = read(output / 'controls.json')
    if (controls['output_seed'], controls['score_seed'], controls['renormalize_target_sum']) != (17, 0, TARGET):
        raise ValueError('Different expression evaluation protocol')
    result = {}
    for folder in folders:
        audit = read(folder / 'audit.json')['arms']
        pair = {}
        for arm in BRANCHES:
            expr = read(output / f'{folder.name}-{arm}.json')
            if (expr['checkpoint_sha256'] != checksum(folder / arm / 'dynamics.pt')
                    or expr['checkpoint_sha256'] != audit[arm]['checkpoint_sha256']):
                raise ValueError('Latent and expression gates must use the same checkpoint')
            pair[arm] = dict(latent=audit[arm]['latent']['passed'], expression=expr['checks'],
                             scores=expr['scores'], passed=audit[arm]['latent']['passed']
                             and all(expr['checks'].values()))
        result[folder.name] = pair
    return result


def ablate(output):
    chosen = read(output / 'lr-selection.json')['selected']
    if chosen is None:
        raise SystemExit('No learning rate passed the paired latent gates.')
    train, held, _ = inputs(CODE / 'data')
    gate = LatentGate(held)
    base = FitConfig(**read(output / chosen['name'] / 'zero/config.json'))
    folders = {0.: output / chosen['name']}
    target = train_expression_target(CODE / 'data', train)
    for weight in (.5, 2.):
        folders[weight] = output / f'expr-weight{weight:g}'
        fit_pair(replace(base, expr_mean_loss_weight=weight), train, gate, folders[weight], target)
    pairs = paired_expression(folders.values(), output / 'expression-tune')
    values = {w: pairs[p.name] for w, p in folders.items()}
    qualified = [w for w, pair in values.items() if all(a['passed'] for a in pair.values())]
    def mean_mmd(w):
        return np.mean([values[w][a]['scores']['mmd_u'] for a in BRANCHES])
    pool = list(qualified)
    if 0. in qualified:
        pool = [w for w in qualified if w and mean_mmd(w) < mean_mmd(0.)
                and all(values[w][a]['scores'][k] >= values[0.][a]['scores'][k] - .02
                        for k in ('de_score', 'de_direction') for a in BRANCHES)] or [0.]
    weight = min(pool, key=mean_mmd) if pool else None
    locked = asdict(replace(base, expr_mean_loss_weight=weight)) if weight is not None else None
    write_json(output / 'weight-selection.json', dict(results=values, qualified=qualified, config=locked))
    if locked is None:
        raise SystemExit('Stop: no expression weight passed all nine gates for both branches.')


def formal(output):
    chosen = read(output / 'weight-selection.json')['config']
    if chosen is None:
        raise SystemExit('No eligible configuration for formal training.')
    base = FitConfig(**chosen)
    train, held, _ = inputs(CODE / 'data')
    gate = LatentGate(held)
    target = train_expression_target(CODE / 'data', train) if base.expr_mean_loss_weight else None
    audits = {}
    for seed in SEEDS:
        folder = output / 'release' / f'formal-{seed}'
        audit = fit_pair(replace(base, seed=seed), train, gate, folder, target)
        expr = paired_expression([folder], output / f'expression-{seed}')[folder.name]
        audits[seed] = dict(**audit, early_checks=expr)
        passed = all(a['passed'] for a in expr.values())
        write_json(output / 'model-audit.json', dict(seeds=audits, all_six_passed=passed and seed == SEEDS[-1]))
        if not passed:
            raise SystemExit(f'Stop: formal seed {seed} did not pass all nine checks on both branches.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = dict(task1=task1, screen=screen, screen_v2=lambda out: screen(out, revised=True), source_type_trial=source_type_trial, ablate=ablate, formal=formal)
    parser.add_argument('action', choices=actions)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    actions[args.action](args.output)


if __name__ == '__main__':
    main()
