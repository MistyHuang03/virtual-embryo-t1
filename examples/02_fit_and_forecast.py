"""v0.2.0 的合成拟合、检查点和独立外推验收。见 README.md。"""

import argparse
from dataclasses import asdict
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
from torch.nn import functional as F

from embryo_dynamics import __version__
from embryo_dynamics.contracts import ParticleState
from embryo_dynamics.evaluate import score_forecast, weighted_moments
from embryo_dynamics.predict import copy_last, fixed_type_prediction, predict
from embryo_dynamics.solver import simulate, target_schedule
from embryo_dynamics.synthetic import GAUSSIAN_DIFFUSION, GAUSSIAN_DRIFT, gaussian_snapshot, typed_gaussian_snapshot
from embryo_dynamics.train import FitConfig, fit, load_checkpoint, save_checkpoint

SEEDS = (17, 29, 43)
TRAIN_COUNT = 2_000
EVAL_COUNT = 768
HORIZONS = (2.0, 4.0)
PROJECTION_COUNT = 32
PROJECTION_SEED = 12_347
SHIFT_TOLERANCE = 0.12
READOUT_ACCURACY_MIN = 0.95
SEED_OFFSETS = dict(train_t0=1000, train_t1=2000, heldout_t0=3000, source_t1=4000, prediction=5000,
                    reference=6000, reference_repeat=7000, step_halving=8000)


def generator(seed):
    return torch.Generator().manual_seed(seed)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def translation_snapshot(time, count, stream):
    return gaussian_snapshot(time, count, stream, diffusion=0)


def readout_metrics(fitted, heldout):
    """在独立 t=0、1 快照上查看类型准确率、Brier 分数和混淆计数。"""
    rows = {}
    for snapshot in heldout:
        with torch.no_grad():
            probs = fitted.motion.type_probs(snapshot.z)
        num_types = len(snapshot.type_vocab)
        one_hot = F.one_hot(snapshot.cell_type, num_types)
        predicted_labels = probs.argmax(1)
        confusion = torch.bincount(snapshot.cell_type * num_types + predicted_labels,
                                   minlength=num_types**2).reshape(num_types, num_types)
        rows[snapshot.time] = dict(accuracy=float((predicted_labels == snapshot.cell_type).double().mean()),
                                   brier=float((probs - one_hot).square().sum(1).mean()),
                                   confusion_counts=confusion.tolist())
    return rows


def assert_reload(fitted, reloaded, source, prediction_seed):
    before = predict(fitted, source, HORIZONS, seed=prediction_seed)
    after = predict(reloaded, source, HORIZONS, seed=prediction_seed)
    for time in HORIZONS:
        for name in ('z', 'weight', 'type_probs'):
            torch.testing.assert_close(getattr(before[time], name), getattr(after[time], name), rtol=0, atol=0)
    return after


@torch.no_grad()
def step_halving(reloaded, source, seed):
    """用同一组 Brownian 位移对照粗步和细步，测量学到的非恒定漂移。"""
    step = reloaded.config.max_step
    count = sum(n for _, n, _ in target_schedule(source.time, HORIZONS, step))
    paired = torch.randn((count, 2, *source.z.shape), dtype=source.z.dtype, generator=generator(seed))
    initial = ParticleState.from_snapshot(source)
    coarse = simulate(initial, HORIZONS, reloaded.motion, diffusion=reloaded.config.diffusion,
                      max_step=step, standard_noise=paired.sum(1) / sqrt(2))
    fine = simulate(initial, HORIZONS, reloaded.motion, diffusion=reloaded.config.diffusion,
                    max_step=step / 2, standard_noise=paired.flatten(0, 1))
    return {time: dict(rmse=float((coarse[time].z - fine[time].z).square().mean().sqrt()),
                       max_error=float((coarse[time].z - fine[time].z).abs().max()))
            for time in HORIZONS}


def experiment(run_dir, seed, sample, configs, directions, *, translation):
    """先用两张训练快照拟合并保存全部变体，随后打开独立参考。"""
    train = tuple(sample(time, TRAIN_COUNT, generator(seed + SEED_OFFSETS[f'train_t{time}'])) for time in (0, 1))
    fitted_models = {}
    for name, config in configs.items():
        folder = run_dir / name / f'seed_{seed}'
        folder.mkdir(parents=True, exist_ok=False)
        fitted = fit(train, config)
        write_json(folder / 'training.json', fitted.history)
        checkpoint = folder / 'model.pt'
        save_checkpoint(fitted, checkpoint)
        fitted_models[name] = fitted, load_checkpoint(checkpoint)

    heldout_t0 = sample(0, EVAL_COUNT, generator(seed + SEED_OFFSETS['heldout_t0']))
    observed_t1 = sample(1, EVAL_COUNT, generator(seed + SEED_OFFSETS['source_t1']))
    reference = {time: sample(time, EVAL_COUNT, generator(seed + SEED_OFFSETS['reference'] + int(time)))
                 for time in HORIZONS}
    repeat = {time: sample(time, EVAL_COUNT, generator(seed + SEED_OFFSETS['reference_repeat'] + int(time)))
              for time in HORIZONS}
    pred_seed = seed + SEED_OFFSETS['prediction']
    scales = next(iter(fitted_models.values()))[0].kernel_scales
    models = {}
    for name, (fitted, reloaded) in fitted_models.items():
        terminal = predict(reloaded, heldout_t0, [1.0], seed=pred_seed)[1.0]
        forecasts = assert_reload(fitted, reloaded, observed_t1, pred_seed)
        observed_shift = weighted_moments(terminal)[0] - heldout_t0.z.mean(0)
        shift_error = float((observed_shift - observed_shift.new_tensor(GAUSSIAN_DRIFT)).abs().max())
        readout = readout_metrics(reloaded, (heldout_t0, observed_t1))
        if translation and shift_error > SHIFT_TOLERANCE:
            raise RuntimeError(f'平移算例的均值位移误差超限，seed={seed}: {shift_error}')
        if not translation and min(row['accuracy'] for row in readout.values()) < READOUT_ACCURACY_MIN:
            raise RuntimeError(f'类型读出准确率未达到预设阈值，seed={seed}, model={name}')
        models[name] = dict(heldout_t1=score_forecast(terminal, observed_t1, directions, scales),
                            heldout_t0_mean_shift=observed_shift.tolist(), mean_shift_error=shift_error,
                            readout=readout, forecast={
                                time: score_forecast(forecasts[time], reference[time], directions, scales)
                                for time in HORIZONS
                            }, checkpoint_replay='exact')

    persistent = copy_last(observed_t1, HORIZONS)
    repeated = {time: fixed_type_prediction(ParticleState.from_snapshot(snapshot), snapshot)
                for time, snapshot in repeat.items()}
    results = dict(kernel_scales=scales, models=models,
                   copy_last={time: score_forecast(persistent[time], reference[time], directions, scales)
                              for time in HORIZONS},
                   independent_repeat={time: score_forecast(repeated[time], reference[time], directions, scales)
                                       for time in HORIZONS})
    if not translation:
        results['sde_coupled_step_halving'] = step_halving(fitted_models['sde'][1], observed_t1,
                                                          seed + SEED_OFFSETS['step_halving'])
    return results


def plot_scores(path, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
    names = ('copy_last', 'ode', 'sde', 'sde_no_joint', 'independent_repeat')
    labels = ('copy_last', 'ODE', 'SDE', 'SDE without\njoint MMD', 'Independent\nrepeat')
    typed_rows = [row['typed_diffusion'] for row in metrics.values()]
    for ax, metric, title in zip(axes, ('sliced_w2', 'type_tv'), ('Sliced W₂', 'Type total variation')):
        width = 0.32
        for time, color, sign in zip(HORIZONS, ('#1e617d', '#b2602b'), (-1, 1)):
            values = [mean((row[name] if name in row else row['models'][name]['forecast'])[time][metric]
                           for row in typed_rows) for name in names]
            ax.bar([i + sign * width / 2 for i in range(len(names))], values, width, color=color, label=f't={time:g}')
        ax.set_xticks(range(len(names)), labels, fontsize=8)
        ax.set_title(title)
        ax.legend(frameon=False)
    fig.suptitle('Typed Gaussian forecasts · mean across 3 seeds')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def archive_source(output):
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / 'embryo_dynamics').glob('*.py')) + sorted((root / 'tests').glob('*.py'))
    hashes = {}
    for file in (*files, Path(__file__).resolve(), root / 'requirements.txt'):
        relative = file.relative_to(root)
        dest = output / 'source' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, dest)
        hashes[str(relative)] = hashlib.sha256(dest.read_bytes()).hexdigest()
    return hashes


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    directions = F.normalize(torch.randn((PROJECTION_COUNT, 2), dtype=torch.float64,
                                         generator=generator(PROJECTION_SEED)), dim=1)
    configs = {seed: dict(translation_ode=FitConfig(seed=seed, joint_steps=0), ode=FitConfig(seed=seed),
                          sde=FitConfig(seed=seed, diffusion=GAUSSIAN_DIFFUSION),
                          sde_no_joint=FitConfig(seed=seed, diffusion=GAUSSIAN_DIFFUSION, joint_strength=0))
               for seed in SEEDS}
    resolved = dict(seeds=SEEDS, fit={s: {k: asdict(v) for k, v in c.items()} for s, c in configs.items()},
                    train_count_per_snapshot=TRAIN_COUNT, evaluation_count_per_snapshot=EVAL_COUNT,
                    train_times=(0.0, 1.0), forecast_source_time=1.0, forecast_times=HORIZONS,
                    projection_directions=directions.tolist(), mean_shift_tolerance=SHIFT_TOLERANCE,
                    readout_accuracy_min=READOUT_ACCURACY_MIN)
    write_json(output / 'config.json', resolved)
    hashes = archive_source(output)
    metrics = {}
    for seed in SEEDS:
        cfg = configs[seed]
        print(f'运行种子 {seed}，先训练再做独立评价', flush=True)
        translation = experiment(output, seed, translation_snapshot, {'translation_ode': cfg['translation_ode']},
                                 directions, translation=True)
        typed = experiment(output, seed, typed_gaussian_snapshot, {k: cfg[k] for k in ('ode', 'sde', 'sde_no_joint')},
                           directions, translation=False)
        metrics[seed] = dict(translation=translation, typed_diffusion=typed)

    plot_scores(output / 'forecast_metrics.png', metrics)
    write_json(output / 'metrics.json', metrics)
    write_json(output / 'manifest.json', dict(
        software_version=__version__, protocol='synthetic_two_snapshots_motion_v1', source_sha256=hashes,
        python=platform.python_version(), torch=torch.__version__, matplotlib=matplotlib.__version__,
        machine=platform.machine(), platform=platform.platform(), device='cpu', dtype='float64', threads=1,
        deterministic_algorithms=True, seed_offsets=SEED_OFFSETS, projection_seed=PROJECTION_SEED,
        representations=dict(translation='synthetic/gaussian-2d', typed_diffusion='synthetic/typed-gaussian-2d'),
        type_vocabularies=dict(translation=['cell'], typed_diffusion=['below_threshold', 'above_threshold']),
        coordinate_transform='identity', reference='independent samples from analytic Gaussian marginals',
        checkpoints=sorted(str(path.relative_to(output)) for path in output.glob('*/*/model.pt')),
        scoring='weighted empirical sliced W2, multiscale feature/joint MMD² and type composition TV',
    ))
    shift_error = max(row['translation']['models']['translation_ode']['mean_shift_error'] for row in metrics.values())
    min_accuracy = min(score['accuracy'] for row in metrics.values()
                       for score in row['typed_diffusion']['models']['sde']['readout'].values())
    (output / 'summary.md').write_text(
        '# v0.2.0 合成拟合与外推验收\n\n'
        f'三个种子的最大平移误差为 {shift_error:.4f} 潜单位/日。'
        f'类型读出在 t=0、1 的最低独立准确率为 {min_accuracy:.2%}。12 个 checkpoint 重新加载后逐项复现预测。\n\n'
        '从独立 t=1 快照预测 t=2、4。`metrics.json` 含 `copy_last`、ODE、固定扩散 SDE、关闭联合 MMD '
        '和两个独立真值快照间的采样噪声参照。`forecast_metrics.png` 展示有类型算例的跨种子平均结果。\n\n'
        '验收使用合成数据，估计值描述相应数据和既定配置。下一版比较相对增长与仅运动的模型。\n',
        encoding='utf-8',
    )
    print(f'v{__version__} 合成拟合与外推验收通过\n{output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='新建运行目录')
    run(parser.parse_args().output)
