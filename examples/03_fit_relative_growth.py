"""固定两群体的带权拟合、零增长消融和终点抽样验收。见 README.md。"""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from math import sqrt
from pathlib import Path
import platform
import shutil
from statistics import mean

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from embryo_dynamics import __version__
from embryo_dynamics.contracts import ParticleState
from embryo_dynamics.data import StratifiedSampler, type_masses
from embryo_dynamics.evaluate import score_forecast, type_mass
from embryo_dynamics.predict import predict, sample_prediction
from embryo_dynamics.solver import simulate
from embryo_dynamics.synthetic import GROWTH_GAP, group_growth_rate, growth_fraction, growth_snapshot, zero_drift
from embryo_dynamics.train import FitConfig, fit, load_checkpoint, save_checkpoint

SEEDS = (17, 29, 43)
TRAIN_COUNT = 2_000
EVAL_COUNT = 768
TERMINAL_COUNT = 4_000
TIMES = (1.0, 2.0, 4.0)
PROJECTION_SEED = 12_347
PROJECTION_COUNT = 32
SEED_OFFSETS = dict(train_source=1000, train_target=2000, observed_t0=3000, observed_t1=4000,
                    reference=5000, simulate=6000, terminal=7000, stratified_check=8000)
COMMON_SHIFT = 2.0
NUMERIC_TOLERANCE = 1e-12
FIT_MASS_TOLERANCE = 0.08


def generator(seed):
    return torch.Generator().manual_seed(seed)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def draw_snapshot(time, count, seed, *, balanced_start=False):
    return growth_snapshot(time, count, generator(seed), balanced_start=balanced_start)


def check_analytic(source):
    initial = ParticleState.from_snapshot(source)
    states = simulate(initial, TIMES, zero_drift, growth_rate=group_growth_rate)
    shifted = simulate(initial, TIMES, zero_drift, growth_rate=lambda z: group_growth_rate(z) + COMMON_SHIFT)
    result = {}
    for time in TIMES:
        actual = float(states[time].weight @ source.cell_type.to(source.z.dtype))
        error = abs(actual - growth_fraction(time))
        shift_error = float((states[time].weight - shifted[time].weight).abs().max())
        if max(error, shift_error) > NUMERIC_TOLERANCE:
            raise RuntimeError(f'解析比例或公共偏移验证失败，t={time}')
        result[time] = dict(positive_mass=actual, mass_error=error, max_common_shift_weight_error=shift_error)
    return result


def check_batch_mass(observed, batch_size, seed):
    weight = ParticleState.from_snapshot(observed).weight
    sampler = StratifiedSampler(observed.cell_type, weight, len(observed.type_vocab), batch_size)
    labels = observed.cell_type[sampler.draw(generator(seed))]
    mass = type_masses(labels, sampler.weight, len(observed.type_vocab))
    empirical = type_masses(observed.cell_type, weight, len(observed.type_vocab))
    torch.testing.assert_close(mass, empirical, rtol=0, atol=NUMERIC_TOLERANCE)
    return dict(original_mass=empirical.tolist(), restored_mass=mass.tolist(),
                sample_counts=torch.bincount(labels, minlength=len(observed.type_vocab)).tolist())


def check_reloaded(fitted, restored, source, times, seed):
    before = predict(fitted, source, times, seed=seed)
    after = predict(restored, source, times, seed=seed)
    for time in times:
        for field in ('z', 'weight', 'type_probs'):
            torch.testing.assert_close(getattr(after[time], field), getattr(before[time], field), rtol=0, atol=0)
    return after


def assess(prediction, source, target, directions, scales, seed):
    """除分布分数外，报告按起点质量加权的虚假移动。"""
    initial = ParticleState.from_snapshot(source)
    traveled = (prediction.z - source.z).norm(dim=1)
    final_group = prediction.z[:, 0] > 0
    crossed = final_group != (source.z[:, 0] > 0)
    positive = float(type_mass(prediction)[1])
    sample = sample_prediction(prediction, TERMINAL_COUNT, seed)
    sampled_positive = float((sample.cell_type == 1).double().mean())
    se = sqrt(positive * (1 - positive) / TERMINAL_COUNT)
    if abs(sampled_positive - positive) > 5 * se + 1 / TERMINAL_COUNT:
        raise RuntimeError(f'终点抽样的类型比例超出 Monte Carlo 容差，t={prediction.time}')
    empirical_source = float(initial.weight @ source.cell_type.to(source.z.dtype))
    score = score_forecast(prediction, target, directions, scales)
    score.update(analytic_positive_mass_from_source=growth_fraction(prediction.time - source.time, empirical_source),
                 initial_mass_mean_displacement=float(initial.weight @ traveled),
                 initial_mass_crossing_fraction=float(initial.weight @ crossed.to(source.z.dtype)),
                 geometric_positive_mass=float(prediction.weight @ final_group.to(source.z.dtype)),
                 terminal_sample_positive_mass=sampled_positive,
                 source_time=source.time)
    payload = dict(time=prediction.time, representation_id=prediction.representation_id,
                   type_vocab=prediction.type_vocab, z=prediction.z, weight=prediction.weight,
                   type_probs=prediction.type_probs, diagnostics=prediction.diagnostics,
                   sample_z=sample.z, sample_cell_type=sample.cell_type)
    return score, payload


def experiment(output, seed, configs, directions):
    train_source = draw_snapshot(0, TRAIN_COUNT, seed + SEED_OFFSETS['train_source'], balanced_start=True)
    train_target = draw_snapshot(1, TRAIN_COUNT, seed + SEED_OFFSETS['train_target'])
    models = {}
    for name, config in configs.items():
        folder = output / name / f'seed_{seed}'
        folder.mkdir(parents=True, exist_ok=False)
        fitted = fit((train_source, train_target), config)
        write_json(folder / 'training.json', fitted.history)
        checkpoint = folder / 'model.pt'
        save_checkpoint(fitted, checkpoint)
        models[name] = fitted, load_checkpoint(checkpoint), folder

    zero = draw_snapshot(0, EVAL_COUNT, seed + SEED_OFFSETS['observed_t0'], balanced_start=True)
    one = draw_snapshot(1, EVAL_COUNT, seed + SEED_OFFSETS['observed_t1'])
    refs = {time: draw_snapshot(time, EVAL_COUNT, seed + SEED_OFFSETS['reference'] + int(time)) for time in TIMES}
    forecast_sources = {1.0: zero, 2.0: one, 4.0: one}
    sim_seed = seed + SEED_OFFSETS['simulate']
    results = dict(oracle=check_analytic(zero), stratified=check_batch_mass(
        train_target, configs['with_growth'].batch_size, seed + SEED_OFFSETS['stratified_check']), models={})
    for name, (fitted, restored, folder) in models.items():
        forecasts = check_reloaded(fitted, restored, zero, [1.0], sim_seed)
        forecasts.update(check_reloaded(fitted, restored, one, [2.0, 4.0], sim_seed))
        rows, payloads = {}, {}
        for time in TIMES:
            rows[time], payloads[time] = assess(forecasts[time], forecast_sources[time], refs[time], directions,
                                                 fitted.kernel_scales, seed + SEED_OFFSETS['terminal'] + int(time))
        torch.save(payloads, folder / 'predictions.pt')
        row = dict(score=rows, checkpoint_replay='exact')
        if fitted.growth is not None:
            rate = fitted.growth.type_rates().tolist()
            row.update(centered_type_rates=rate, learned_rate_gap=rate[1] - rate[0])
            # 平移增长率的零点，位置沿同一自治场推进。此解析场景 D=0。
            state = simulate(ParticleState.from_snapshot(one), [2.0, 4.0], restored.motion,
                             max_step=restored.config.max_step,
                             growth_rate=lambda z: restored.growth_rate(z) + COMMON_SHIFT)
            shift_error = max(float((state[t].weight - forecasts[t].weight).abs().max()) for t in (2.0, 4.0))
            row['max_learned_common_shift_weight_error'] = shift_error
            if shift_error > NUMERIC_TOLERANCE:
                raise RuntimeError(f'学习增长的公共偏移检验失败，seed={seed}')
            endpoint = rows[1.0]
            if abs(endpoint['type_mass'][1] - endpoint['analytic_positive_mass_from_source']) > FIT_MASS_TOLERANCE:
                raise RuntimeError(f'学习增长的独立 t=1 比例超限，seed={seed}')
        results['models'][name] = row
    return results


def plot_metrics(path, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), layout='constrained')
    for name, label, color in (('motion_only', 'Motion only', '#ad6230'),
                               ('with_growth', 'Motion with growth', '#236b85')):
        rows = [result['models'][name]['score'] for result in metrics.values()]
        positive_mass = [mean(row[t]['type_mass'][1] for row in rows) for t in TIMES]
        displacement = [mean(row[t]['initial_mass_mean_displacement'] for row in rows) for t in TIMES]
        for ax, values in zip(axes, (positive_mass, displacement)):
            # t=1 由 t=0 起步，另外两个终点共用独立的 t=1 起点。
            ax.plot(TIMES[:1], values[:1], 'o', color=color)
            ax.plot(TIMES[1:], values[1:], 'o-', color=color, label=label)
    axes[0].plot(TIMES, [growth_fraction(t) for t in TIMES], 's--', color='#5e5f60', label='Analytic population')
    axes[0].set(ylabel='Positive-type mass', ylim=(0.0, 1.0))
    axes[1].set(ylabel='Mean displacement', ylim=(0.0, None))
    for ax in axes:
        ax.set(xlabel='Target day', xticks=TIMES)
        ax.legend(frameon=False)
    fig.suptitle('Stable groups · independent starts at t=0 and t=1 · mean across 3 seeds')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def archive_source(output):
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / 'embryo_dynamics').glob('*.py')) + sorted((root / 'tests').glob('*.py'))
    hashes = {}
    for original in (*files, Path(__file__).resolve(), root / 'requirements.txt'):
        relative = original.relative_to(root)
        path = output / 'source' / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, path)
        hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    directions = F.normalize(torch.randn((PROJECTION_COUNT, 2), dtype=torch.float64,
                                         generator=generator(PROJECTION_SEED)), dim=1)
    configs = {}
    for seed in SEEDS:
        motion = FitConfig(seed=seed, warmup_steps=15, joint_steps=260, balance_types=True, joint_strength=1.0,
                           sinkhorn_epsilon=0.3, sinkhorn_iterations=30, growth_learning_rate=0.02)
        configs[seed] = dict(motion_only=motion, with_growth=replace(motion, growth_rate_bound=1.0))
    write_json(output / 'config.json', dict(seeds=SEEDS, train_times=(0.0, 1.0), forecast_source_time=1.0,
               target_times=(2.0, 4.0), training_cells_per_snapshot=TRAIN_COUNT, evaluation_cells_per_snapshot=EVAL_COUNT,
               terminal_samples=TERMINAL_COUNT, analytic_rate_gap=GROWTH_GAP, common_shift=COMMON_SHIFT,
               numeric_tolerance=NUMERIC_TOLERANCE, fit_mass_tolerance=FIT_MASS_TOLERANCE,
               projection_directions=directions.tolist(), fit={seed: {n: asdict(c) for n, c in models.items()}
                                                              for seed, models in configs.items()}))
    hashes = archive_source(output)
    metrics = {}
    for seed, config in configs.items():
        print(f'运行种子 {seed}，拟合零增长和相对增长两种模型', flush=True)
        metrics[seed] = experiment(output, seed, config, directions)
    plot_metrics(output / 'growth_ablation.png', metrics)
    write_json(output / 'metrics.json', metrics)
    write_json(output / 'manifest.json', dict(
        software_version=__version__, protocol='synthetic_stable_type_growth_v1', source_sha256=hashes,
        python=platform.python_version(), torch=torch.__version__, matplotlib=matplotlib.__version__,
        machine=platform.machine(), platform=platform.platform(), device='cpu', dtype='float64', threads=1,
        deterministic_algorithms=True, seed_offsets=SEED_OFFSETS, projection_seed=PROJECTION_SEED,
        representation_id='synthetic/relative-growth-2d', type_vocab=['negative', 'positive'],
        coordinate_transform='identity', reference='independent draws from analytic stable-group marginals',
        checkpoints=sorted(str(p.relative_to(output)) for p in output.glob('*/*/model.pt')),
        forecasts=sorted(str(p.relative_to(output)) for p in output.glob('*/*/predictions.pt')),
    ))
    gap = mean(row['models']['with_growth']['learned_rate_gap'] for row in metrics.values())
    (output / 'summary.md').write_text(
        '# v0.3.0 相对增长验收\n\n'
        f'三个种子通过解析比例、类型质量修正、公共增长偏移和终点抽样检验。'
        f'平均学习增长差为 {gap:.4f} day⁻¹，真值为 log(2) ≈ {GROWTH_GAP:.4f} day⁻¹。'
        '六个 checkpoint 重载后逐项复现预测。\n\n'
        '`metrics.json` 记录逐种子比例、带权分布分数、ESS、位移和跨群质量。'
        '`growth_ablation.png` 汇总零增长和学习增长模型。各模型目录中的 `predictions.pt` 同时保存带权预测和等权联合样本。\n',
        encoding='utf-8',
    )
    print(f'v{__version__} 相对增长验收通过\n{output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='新建运行目录')
    run(parser.parse_args().output)
