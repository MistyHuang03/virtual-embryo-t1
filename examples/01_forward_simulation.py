"""运行 v0.1.0 解析验收，保存指标、图和运行记录。见 README.md。"""

import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
import platform
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from embryo_dynamics import __version__
from embryo_dynamics.contracts import ParticleState
from embryo_dynamics.evaluate import type_mass, weighted_moments
from embryo_dynamics.predict import copy_last, fixed_type_prediction
from embryo_dynamics.solver import simulate, target_schedule
from embryo_dynamics.synthetic import (
    GAUSSIAN_DIFFUSION, GAUSSIAN_DRIFT, GROWTH_GAP, constant_drift, gaussian_moments,
    gaussian_snapshot, group_growth_rate, growth_fraction, growth_snapshot, zero_drift,
)

COUNT = 2_000
SEEDS = (17, 29, 43)
STEP = 0.125
VALIDATION_TIMES = (1.0, 2.0, 4.0)
FORECAST_TIMES = (2.0, 4.0)
ROUND_OFF = 1e-12


def random_stream(seed):
    return torch.Generator().manual_seed(seed)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def predictions(source, targets, drift, **solver_options):
    states = simulate(ParticleState.from_snapshot(source), targets, drift, **solver_options)
    return {time: fixed_type_prediction(state, source) for time, state in states.items()}


def moment_errors(prediction):
    """解析高斯矩的逐元素误差及按理论 Monte Carlo 标准误差归一的最大值。"""
    exact_mean, exact_cov = gaussian_moments(prediction.time)
    mean, cov = weighted_moments(prediction)
    mean_error = (mean - exact_mean).abs()
    cov_error = (cov - exact_cov).abs()
    variances = exact_cov.diag()
    mean_se = (variances / COUNT).sqrt()
    cov_se = ((exact_cov.square() + variances[:, None] * variances) / (COUNT - 1)).sqrt()
    return dict(
        mean=mean.tolist(), covariance=cov.tolist(),
        max_mean_error=float(mean_error.max()), max_cov_error=float(cov_error.max()),
        max_standard_errors=float(torch.maximum((mean_error / mean_se).max(), (cov_error / cov_se).max())),
        **prediction.diagnostics,
    )


def check_gaussian(source, targets, seed):
    # 以两次细步增量的和构造同一路径的粗步 Brownian 增量。
    coarse_count = sum(n for _, n, _ in target_schedule(source.time, targets, STEP))
    paired_noise = torch.randn((coarse_count, 2, *source.z.shape), dtype=source.z.dtype,
                               generator=random_stream(seed))
    coarse = predictions(source, targets, constant_drift, diffusion=GAUSSIAN_DIFFUSION,
                         max_step=STEP, standard_noise=paired_noise.sum(1) / sqrt(2))
    fine = predictions(source, targets, constant_drift, diffusion=GAUSSIAN_DIFFUSION,
                       max_step=STEP / 2, standard_noise=paired_noise.flatten(0, 1))
    no_diffusion = predictions(source, targets, constant_drift, max_step=STEP)
    baseline = copy_last(source, targets)
    rows = {}
    for time in targets:
        observed = moment_errors(coarse[time])
        fine_error = float((coarse[time].z - fine[time].z).abs().max())
        check(observed['max_standard_errors'] <= 5, f"高斯矩超过 5 个标准误差，t={time}, seed={seed}")
        check(fine_error < ROUND_OFF, f"耦合粗细步路径不一致，t={time}, seed={seed}")
        rows[time] = dict(known_sde=observed, copy_last=moment_errors(baseline[time]),
                          no_diffusion=moment_errors(no_diffusion[time]), max_coupled_path_error=fine_error)
    return rows, coarse, baseline


def check_growth(source, targets):
    """分别对照解析比例、半步长、公共增长平移和零增长。"""
    grown = predictions(source, targets, zero_drift, growth_rate=group_growth_rate, max_step=STEP)
    fine = predictions(source, targets, zero_drift, growth_rate=group_growth_rate, max_step=STEP / 2)
    shifted = predictions(source, targets, zero_drift, growth_rate=lambda z: group_growth_rate(z) + 3,
                          max_step=STEP)
    baseline = copy_last(source, targets)
    initial_fraction = float(type_mass(baseline[targets[0]])[1])
    rows = {}
    for time in targets:
        current = grown[time]
        fraction = float(type_mass(current)[1])
        exact = growth_fraction(time - source.time, initial_fraction)
        error = abs(fraction - exact)
        fine_error = float((current.weight - fine[time].weight).abs().max())
        shift_error = float((current.weight - shifted[time].weight).abs().max())
        check(torch.equal(current.z, source.z), f"稳定群体的位置改变，t={time}")
        check(max(error, fine_error, shift_error) < ROUND_OFF, f"增长解析或不变性检查失败，t={time}")
        rows[time] = dict(fraction=fraction, exact_from_source=exact, population_fraction=growth_fraction(time),
                          absolute_error=error, max_step_halving_weight_error=fine_error,
                          max_common_shift_weight_error=shift_error, zero_growth_fraction=initial_fraction,
                          **current.diagnostics)
    return rows


def plot_forecasts(path, gaussian, baseline, truth, growth_rows, growth_truth):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for column, time in enumerate(FORECAST_TIMES):
        ax = axes[0, column]
        for name, z, color in (("copy_last", baseline[time].z, "#c57c25"),
                               ("independent snapshot", truth[time].z, "#52758a"),
                               ("known SDE", gaussian[time].z, "#21835b")):
            ax.scatter(*z[::4].T, s=6, alpha=0.3, label=name, color=color)
        ax.set(title=f"Gaussian forecast at t={time:g}", xlabel="z₁", ylabel="z₂",
               xlim=(-1, 4.3), ylim=(-3.4, 1.2))
        ax.set_aspect("equal")
        ax.legend(loc="upper right", fontsize=8)
        ax = axes[1, column]
        row = growth_rows[time]
        names = ["copy_last", "Known\ngrowth", "Independent\nsnapshot", "Analytic\npopulation"]
        values = [row['zero_growth_fraction'], row['fraction'], growth_truth[time], row['population_fraction']]
        ax.bar(names, values, color=["#c57c25", "#21835b", "#52758a", "#8e8e8e"])
        ax.set(title=f"Relative growth forecast at t={time:g}", ylabel="Positive-group mass", ylim=(0, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    metrics = {}
    for seed in SEEDS:
        g0 = gaussian_snapshot(0, COUNT, random_stream(seed))
        g1 = gaussian_snapshot(1, COUNT, random_stream(seed + 1_000))
        r0 = growth_snapshot(0, COUNT, random_stream(seed + 2_000), balanced_start=True)
        r1 = growth_snapshot(1, COUNT, random_stream(seed + 3_000))
        forward, _, _ = check_gaussian(g0, VALIDATION_TIMES, seed + 4_000)
        forecast, gaussian, baseline = check_gaussian(g1, FORECAST_TIMES, seed + 5_000)
        growth_forward = check_growth(r0, VALIDATION_TIMES)
        growth_forecast = check_growth(r1, FORECAST_TIMES)
        truth = {time: gaussian_snapshot(time, COUNT, random_stream(seed + 6_000 + int(time)))
                 for time in FORECAST_TIMES}
        growth_truth = {time: float((growth_snapshot(time, COUNT, random_stream(seed + 7_000 + int(time)))
                                    .cell_type == 1).double().mean()) for time in FORECAST_TIMES}
        metrics[seed] = dict(gaussian_from_t0=forward, gaussian_from_observed_t1=forecast,
                             growth_from_t0=growth_forward, growth_from_observed_t1=growth_forecast,
                             independent_gaussian={
                                 time: moment_errors(fixed_type_prediction(ParticleState.from_snapshot(snapshot), snapshot))
                                 for time, snapshot in truth.items()
                             }, independent_growth_fraction=growth_truth)
        if seed == SEEDS[0]:
            plot_forecasts(output / "distributions.png", gaussian, baseline, truth, growth_forecast, growth_truth)

    code_root = Path(__file__).resolve().parents[1]
    source_files = sorted((code_root / "embryo_dynamics").glob("*.py")) + [Path(__file__).resolve(),
                                                                           code_root / "requirements.txt"]
    hashes = {}
    for path in source_files:
        relative = path.relative_to(code_root)
        copied = output / "source" / relative
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copied)
        hashes[str(relative)] = hashlib.sha256(copied.read_bytes()).hexdigest()
    config = dict(count_per_snapshot=COUNT, seeds=SEEDS, max_step=STEP, fine_max_step=STEP / 2,
                  validation_times=VALIDATION_TIMES, forecast_source_time=1, forecast_times=FORECAST_TIMES,
                  diffusion=GAUSSIAN_DIFFUSION, drift=GAUSSIAN_DRIFT, growth_gap=GROWTH_GAP,
                  gaussian_max_standard_errors=5, float64_roundoff_tolerance=ROUND_OFF)
    manifest = dict(software_version=__version__, model_variants=["known_sde", "known_growth", "copy_last",
                                                                 "no_diffusion"],
                    protocol="synthetic_analytic_v1", training_times=[], device="cpu", dtype="float64",
                    representation_ids=["synthetic/gaussian-2d", "synthetic/relative-growth-2d"],
                    type_vocabularies=[["cell"], ["negative", "positive"]], standardization=None,
                    python=platform.python_version(), torch=torch.__version__, matplotlib=matplotlib.__version__,
                    machine=platform.machine(), platform=platform.platform(), source_sha256=hashes,
                    seed_offsets=dict(gaussian_t0=0, gaussian_t1=1_000, growth_t0=2_000, growth_t1=3_000,
                                      simulation_t0=4_000, simulation_t1=5_000,
                                      gaussian_reference="6000 + target time", growth_reference="7000 + target time"),
                    checkpoint=None, thread_count=1)
    for filename, payload in (("config.json", config), ("manifest.json", manifest), ("metrics.json", metrics)):
        (output / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                       encoding="utf-8")
    (output / "summary.md").write_text(
        "# v0.1.0 解析验收\n\n"
        "三个种子均通过高斯矩、耦合步长、相对增长和公共增长偏移检验。"
        "`metrics.json` 记录原始矩误差、比例误差、ESS、独立样本和基线。"
        "`distributions.png` 展示第一个种子从独立 t=1 快照出发的两次预测。\n\n"
        "高斯检验覆盖常漂移和固定扩散。增长检验固定粒子位置。"
        "下一版用未配对快照学习漂移，加入冻结类型读出和反向传播检验。\n",
        encoding="utf-8",
    )
    print(f"v{__version__} 解析验收通过（{len(SEEDS)} 个种子）\n{output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="新建运行目录")
    run(parser.parse_args().output)
