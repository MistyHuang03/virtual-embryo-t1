"""由输入快照连续外推并组装带权结果。见 docs/model.md。"""

from collections.abc import Iterable
from math import isfinite
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .contracts import ParticleState, Prediction, SampleBatch, Snapshot
from .drift.unbalanced_ot import decay_rate, effective_time
from .solver import simulate, target_schedule

if TYPE_CHECKING:
    from .train import FittedDynamics


def fixed_type_prediction(state: ParticleState, source: Snapshot) -> Prediction:
    """以保留行序的状态和起点硬标签构造 [N,K] one-hot 读出，适用于类型固定的算例。"""
    if state.z.shape != source.z.shape or state.z.device != source.z.device or state.time < source.time:
        raise ValueError("状态必须由源快照按原行序向前演化")
    type_probs = F.one_hot(source.cell_type, num_classes=len(source.type_vocab)).to(state.z.dtype)
    return Prediction(state.z, state.weight, type_probs, state.time, source.representation_id, source.type_vocab)


def copy_last(source: Snapshot, target_times: Iterable[float]) -> dict[float, Prediction]:
    """将最后实测快照的联合分布原样用作每个预测时刻的基线。"""
    initial = ParticleState.from_snapshot(source)
    return {
        target: fixed_type_prediction(ParticleState(initial.z, initial.log_weight, target), source)
        for target, _, _ in target_schedule(source.time, target_times, max_step=1.0)
    }


@torch.no_grad()
def predict(
    fitted: 'FittedDynamics', source: Snapshot, target_times: Iterable[float], *, seed: int,
    n_particles: int | None = None, mode: str = 'extrapolate', source_type_first_day: bool | None = None,
    extrapolate_alpha: float = 1.0,
) -> dict[float, Prediction]:
    """由给定实测快照连续推进。返回与输入潜坐标和类型字典一致的带权结果。

    默认使用所有输入行及其采样质量。指定 n_particles 时按质量有放回抽取等权起点。
    初始化抽样和固定扩散使用由 seed 初始化的局部 CPU 随机流。
    """
    fitted.check_snapshot(source)
    config = fitted.config
    if not isfinite(extrapolate_alpha) or not 0 < extrapolate_alpha <= 1:
        raise ValueError('extrapolate_alpha must be in (0, 1]')
    physical_to_solver = None
    if extrapolate_alpha != 1.0:
        if (config.drift, mode, source.time) != ('type_dissipative', 'extrapolate', 1):
            raise ValueError('Damping requires type_dissipative extrapolation from E9.5')
        gamma = decay_rate(extrapolate_alpha)
        # H(1) is exactly alpha; a root-solver residual can add a spurious Euler substep.
        physical_to_solver = {
            t: source.time + (extrapolate_alpha if t == source.time + 1 else effective_time(t - source.time, gamma))
            for t, _, _ in target_schedule(source.time, target_times, config.max_step)
        }
        target_times = sorted(set(physical_to_solver.values()))
    generator = torch.Generator().manual_seed(seed)
    initial = ParticleState.from_snapshot(source)
    initial = ParticleState(fitted.to_work(initial.z), initial.log_weight, initial.time)
    labels = source.cell_type
    moving = config.dissipative_center_mode == 'moving'
    if moving:
        origin = fitted.motion.source_centers(initial.z, initial.weight, labels)
    if n_particles is not None:
        if type(n_particles) is not int or n_particles < 1:
            raise ValueError('n_particles 必须为正整数')
        rows = torch.multinomial(initial.weight, n_particles, replacement=True, generator=generator)
        labels = labels[rows]
        initial = ParticleState(initial.z[rows], initial.z.new_zeros(n_particles), initial.time)
    growth_rate = fitted.working_growth_rate if fitted.growth is not None else None
    use_source = config.source_type_first_day if source_type_first_day is None else source_type_first_day
    if use_source and config.drift != 'type_dissipative':
        raise ValueError('Source-type ablation requires a type-dissipative drift')
    if config.drift == 'prototype_uot':
        times = [t for t, _, _ in target_schedule(source.time, target_times, config.max_step)]
        states = {t: fitted.motion.jump(initial, t, mode, labels=labels) for t in times}
    elif mode != 'extrapolate':
        raise ValueError('Forward UOT evaluation mode only applies to prototype_uot')
    elif use_source:
        times = [t for t, _, _ in target_schedule(source.time, target_times, config.max_step)]
        boundary = initial.time + extrapolate_alpha
        first = sorted(set(min(t, boundary) for t in times))
        q0 = F.one_hot(labels, len(source.type_vocab)).to(initial.z)
        first_growth = (lambda u: fitted.working_growth_rate(u, q0)) if fitted.growth is not None else None
        first_drift = fitted.motion.moving_field(origin, q0) if moving else lambda u: fitted.motion(u, q0)
        states = simulate(initial, first, first_drift, drift_with_time=moving, growth_rate=first_growth,
                          max_step=config.max_step, diffusion=config.diffusion, generator=generator)
        later = [t for t in times if t > boundary]
        if later:
            later_drift = fitted.motion.moving_field(origin, offset=boundary-initial.time) if moving else fitted.motion
            states.update(simulate(states[boundary], later, later_drift, drift_with_time=moving, growth_rate=growth_rate,
                                   max_step=config.max_step, diffusion=config.diffusion, generator=generator))
        states = {t: states[t] for t in times}
    else:
        drift = fitted.motion.moving_field(origin) if moving else fitted.motion
        states = simulate(initial, target_times, drift, drift_with_time=moving, growth_rate=growth_rate,
                          max_step=config.max_step, diffusion=config.diffusion, generator=generator)
    if physical_to_solver is not None:
        states = {t: states[s] for t, s in physical_to_solver.items()}
    return {
        time: Prediction(fitted.to_raw(state.z), state.weight, fitted.motion.type_probs(state.z), time,
                         source.representation_id, source.type_vocab)
        for time, state in states.items()
    }


@torch.no_grad()
def sample_prediction(prediction: Prediction, n_samples: int, seed: int) -> SampleBatch:
    """按全局质量抽位置，再由该粒子同一行的概率抽类型，得到等权样本。"""
    if type(n_samples) is not int or n_samples < 1:
        raise ValueError('n_samples 必须为正整数')
    generator = torch.Generator(device=prediction.z.device).manual_seed(seed)
    rows = torch.multinomial(prediction.weight, n_samples, replacement=True, generator=generator)
    labels = torch.multinomial(prediction.type_probs[rows], 1, generator=generator).squeeze(1)
    return SampleBatch(prediction.z[rows], labels, prediction.time, prediction.representation_id, prediction.type_vocab)
