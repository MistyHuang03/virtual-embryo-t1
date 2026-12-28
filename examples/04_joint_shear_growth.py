"""双群体剪切扩散及相对增长的独立解析快照与基线对照。"""

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from math import exp
from pathlib import Path
import platform
import shutil

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
import torch
import torch.nn.functional as F

from embryo_dynamics import __version__
from embryo_dynamics.contracts import ParticleState, Snapshot
from embryo_dynamics.evaluate import score_forecast, type_mass
from embryo_dynamics.predict import copy_last, fixed_type_prediction, predict, sample_prediction
from embryo_dynamics.train import FitConfig, fit, load_checkpoint, save_checkpoint

SEEDS = (17, 29, 43)
TIMES = (0.0, 1.0, 2.0, 4.0)
TARGETS = TIMES[2:]
TRAIN_COUNT = 2000
EVAL_COUNT = 768
D = 0.025
INITIAL_B_MASS = 0.42
VOCAB = ('A', 'B')
REPRESENTATION = 'synthetic/two-group-shear-growth-2d'
OFFSETS = dict(train=1000, observed_t1=2000, reference=3000, repeat=4000,
               solver=5000, plot=6000)
PROJECTION_SEED = 12_347
PROJECTION_COUNT = 32
COLORS = ('#23677f', '#bb572c')
NAMES = dict(copy_last='Copy last', centroid_shift='Per-type mean shift',
             ode_growth='ODE + growth', sde_zero_growth='SDE, zero growth',
             sde_growth='SDE + growth')


@dataclass(frozen=True)
class Group:
    center: tuple[float, float]
    initial_sd: tuple[float, float]
    velocity: tuple[float, float]
    shear: float
    rate: float


GROUPS = (
    Group((-1.20, -0.55), (0.19, 0.14), (0.13, -0.32), -0.25, -0.25),
    Group((1.15, 0.50), (0.17, 0.21), (0.24, 0.15), 0.38, 0.25),
)


def stream(seed):
    return torch.Generator().manual_seed(seed)


def b_mass(time):
    mass_a = (1 - INITIAL_B_MASS) * exp(time * GROUPS[0].rate)
    mass_b = INITIAL_B_MASS * exp(time * GROUPS[1].rate)
    return mass_b / (mass_a + mass_b)


def group_moments(group, time):
    """解析边际矩。仿射剪切矩阵的平方为零，可以直接积分 Brownian 协方差。"""
    x0, y0 = group.center
    u, v = group.velocity
    a = group.shear
    mean = (x0 + u * time, y0 + v * time + a * u * time**2 / 2)
    transport = torch.tensor(((1, 0), (a * time, 1)), dtype=torch.float64)
    initial_cov = torch.tensor(group.initial_sd, dtype=torch.float64).square().diag()
    brownian = transport.new_tensor(((time, a * time**2 / 2),
                                     (a * time**2 / 2, time + a**2 * time**3 / 3)))
    return transport.new_tensor(mean), transport @ initial_cov @ transport.T + 2 * D * brownian


def snapshot(time, count, seed):
    """先以解析群体比例抽标签，再从该类的解析高斯边际抽位置。"""
    generator = stream(seed)
    labels = (torch.rand(count, generator=generator, dtype=torch.float64) < b_mass(time)).long()
    noise = torch.randn((count, 2), generator=generator, dtype=torch.float64)
    means, covariances = zip(*(group_moments(group, time) for group in GROUPS))
    factors = torch.linalg.cholesky(torch.stack(covariances))
    z = torch.stack(means)[labels] + (factors[labels] @ noise[..., None]).squeeze(-1)
    return Snapshot(z, labels, time, REPRESENTATION, VOCAB)


def centroid_shift(train, source):
    """用训练快照内各粗型的均值差作为恒定速度，保留源快照的类型和质量。"""
    means = [torch.stack([s.z[s.cell_type == k].mean(0) for k in range(len(VOCAB))]) for s in train]
    velocity = means[1] - means[0]
    initial = ParticleState.from_snapshot(source)
    return {time: fixed_type_prediction(ParticleState(initial.z + (time - source.time) * velocity[source.cell_type],
                                                       initial.log_weight, time), source) for time in TARGETS}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def fit_configs(seed):
    joint = FitConfig(seed=seed, balance_types=True, warmup_steps=25, joint_steps=200,
                      sinkhorn_epsilon=0.29, sinkhorn_iterations=24, joint_strength=0.7,
                      growth_learning_rate=0.018, diffusion=D, growth_rate_bound=1.0)
    return dict(ode_growth=replace(joint, diffusion=0), sde_zero_growth=replace(joint, growth_rate_bound=0),
                sde_growth=joint)


def experiment(output, seed, directions):
    train = tuple(snapshot(time, TRAIN_COUNT, seed + OFFSETS['train'] + int(time)) for time in TIMES[:2])
    models = {}
    for name, config in fit_configs(seed).items():
        print(f'种子 {seed} · {name}', flush=True)
        fitted = fit(train, config)
        folder = output / name / f'seed_{seed}'
        folder.mkdir(parents=True)
        save_checkpoint(fitted, folder / 'model.pt')
        write_json(folder / 'training.json', fitted.history)
        models[name] = load_checkpoint(folder / 'model.pt')

    observed = snapshot(1.0, EVAL_COUNT, seed + OFFSETS['observed_t1'])
    truth = {time: snapshot(time, EVAL_COUNT, seed + OFFSETS['reference'] + int(time)) for time in TARGETS}
    repeat = {time: snapshot(time, EVAL_COUNT, seed + OFFSETS['repeat'] + int(time)) for time in TARGETS}
    forecasts = dict(copy_last=copy_last(observed, TARGETS), centroid_shift=centroid_shift(train, observed))
    for name, model in models.items():
        forecasts[name] = predict(model, observed, TARGETS, seed=seed + OFFSETS['solver'])
    forecasts['independent_reference'] = {
        time: fixed_type_prediction(ParticleState.from_snapshot(draw), draw) for time, draw in repeat.items()
    }
    scales = models['sde_growth'].kernel_scales
    metrics = {name: {time: score_forecast(pred, truth[time], directions, scales) for time, pred in collection.items()}
               for name, collection in forecasts.items()}
    rates = {name: model.growth.type_rates().tolist() for name, model in models.items() if model.growth is not None}
    result = dict(metrics=metrics, type_growth_rates=rates, observed_t1_b_mass=float(observed.cell_type.double().mean()))
    final = {name: forecasts[name][4.0] for name in NAMES}
    return result, (*train, *truth.values()), truth[4.0], final


def draw_points(ax, z, labels):
    for k, color in enumerate(COLORS):
        subset = z[labels == k]
        ax.scatter(subset[:, 0], subset[:, 1], s=8, color=color, edgecolors='none', alpha=0.45)


def format_grid(fig, axes, low, high):
    for ax in axes.flat:
        ax.set(xlim=(float(low[0]), float(high[0])), ylim=(float(low[1]), float(high[1])))
        ax.set_aspect('equal')
        ax.grid(alpha=0.18)
        ax.label_outer()
    fig.supxlabel('Latent coordinate x')
    fig.supylabel('Latent coordinate y')


def plot_generation(path, snapshots):
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.0), layout='constrained', sharex=True, sharey=True)
    for ax, data in zip(axes.flat, snapshots):
        draw_points(ax, data.z, data.cell_type)
        for group, color in zip(GROUPS, COLORS):
            path_xy = torch.stack([group_moments(group, float(t))[0] for t in torch.linspace(0, data.time, 40)])
            ax.plot(*path_xy.T, color=color, linewidth=1.5, linestyle='--')
            ax.scatter(*path_xy[-1], color=color, marker='x', s=45)
        use = 'Train' if data.time <= 1 else 'Target'
        ax.set_title(f'{use} t={data.time:g} · B {b_mass(data.time):.1%}', fontsize=11)
    points = torch.cat([data.z for data in snapshots])
    format_grid(fig, axes, points.amin(0) - 0.15, points.amax(0) + 0.15)
    fig.savefig(path, dpi=165, facecolor='white')
    plt.close(fig)


def draw_reference_ellipses(ax):
    for group, color in zip(GROUPS, COLORS):
        center, covariance = group_moments(group, 4.0)
        values, vectors = torch.linalg.eigh(covariance)
        angle = float(torch.atan2(vectors[1, 1], vectors[0, 1]).rad2deg())
        patch = Ellipse(center.tolist(), width=float(4 * values[1].sqrt()), height=float(4 * values[0].sqrt()),
                        angle=angle, fill=False, edgecolor=color, linewidth=1.1, linestyle='--')
        ax.add_patch(patch)


def plot_forecasts(path, truth, forecasts, scores):
    fig, axes = plt.subplots(2, 3, figsize=(11.7, 7.6), layout='constrained', sharex=True, sharey=True)
    axes[0, 0].set_title(f'Independent truth · B {float(truth.cell_type.double().mean()):.1%}', fontsize=10)
    draw_points(axes[0, 0], truth.z, truth.cell_type)
    low, high = truth.z.amin(0) - 0.35, truth.z.amax(0) + 0.35
    for i, (name, ax) in enumerate(zip(NAMES, list(axes.flat)[1:])):
        pred = forecasts[name]
        draw = sample_prediction(pred, EVAL_COUNT, SEEDS[0] + OFFSETS['plot'] + i)
        draw_points(ax, draw.z, draw.cell_type)
        outside = ((pred.z < low) | (pred.z > high)).any(1)
        outside_mass = float(pred.weight[outside].sum())
        ax.set_title(f'{NAMES[name]} · B {float(type_mass(pred)[1]):.1%}\n'
                     f'Sliced W₂ {scores[name][4.0]["sliced_w2"]:.3f} · outside {outside_mass:.1%}', fontsize=10)
        if outside_mass >= 0.01:
            inset = ax.inset_axes([0.04, 0.55, 0.43, 0.40])
            draw_points(inset, draw.z, draw.cell_type)
            inset.add_patch(Rectangle(low.tolist(), *(high - low).tolist(),
                                      fill=False, edgecolor='#343434', linewidth=0.9))
            inset.autoscale_view()
            inset.set_xticks([])
            inset.set_yticks([])
            inset.set_title('Full extent', fontsize=7, pad=2)
    for ax in axes.flat:
        draw_reference_ellipses(ax)
    handles = [Line2D([], [], linestyle='none', marker='o', color=c, label=f'Group {name}')
               for name, c in zip(VOCAB, COLORS)]
    handles.append(Line2D([], [], color='#505050', linestyle='--', label='Analytic 2-SD ellipse'))
    format_grid(fig, axes, low, high)
    fig.legend(handles=handles, loc='outside upper center', ncols=3, frameon=False)
    fig.savefig(path, dpi=165, facecolor='white')
    plt.close(fig)


def archive_source(output):
    here = Path(__file__).resolve()
    root = here.parents[1]
    paths = sorted((root / 'embryo_dynamics').glob('*.py')) + [here, root / 'requirements.txt']
    hashes = {}
    for original in paths:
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
    directions = F.normalize(torch.randn((PROJECTION_COUNT, 2), generator=stream(PROJECTION_SEED),
                                         dtype=torch.float64), dim=1)
    write_json(output / 'config.json', dict(seeds=SEEDS, times=TIMES, training_count=TRAIN_COUNT,
               evaluation_count=EVAL_COUNT, D=D, initial_b_mass=INITIAL_B_MASS, groups=[asdict(g) for g in GROUPS],
               offsets=OFFSETS, projection_seed=PROJECTION_SEED, directions=directions.tolist(),
               fit={seed: {n: asdict(cfg) for n, cfg in fit_configs(seed).items()} for seed in SEEDS}))
    hashes = archive_source(output)
    metrics = {}
    for seed in SEEDS:
        results, panels, truth, forecasts = experiment(output, seed, directions)
        metrics[seed] = results
        if seed == SEEDS[0]:
            plot_generation(output / 'data_generation.png', panels)
            plot_forecasts(output / 'forecast_comparison_t4.png', truth, forecasts, results['metrics'])
    write_json(output / 'metrics.json', metrics)
    write_json(output / 'manifest.json', dict(
        software_version=__version__, protocol='synthetic_two_group_shear_growth_v1',
        source_sha256=hashes, device='cpu', dtype='float64', threads=1, deterministic_algorithms=True,
        python=platform.python_version(), torch=torch.__version__, matplotlib=matplotlib.__version__,
        machine=platform.machine(), representation_id=REPRESENTATION, type_vocab=VOCAB,
        plotted_seed=SEEDS[0], checkpoints=sorted(str(p.relative_to(output)) for p in output.glob('*/*/model.pt')),
    ))
    print(f'三种子联合算例完成\n{output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='新建运行目录')
    run(parser.parse_args().output)
