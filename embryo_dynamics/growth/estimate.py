"""在不更新运动、扩散和类型读出的条件下拟合有界增长场。"""

from copy import deepcopy
from dataclasses import dataclass, replace
from math import isfinite, log, sqrt

import torch
import torch.nn.functional as F
from torch import Tensor

from .path_bank import PathBank, build_path_bank
from .registry import BoundedGrowth
from ..contracts import ParticleState, Snapshot
from ..train import FittedDynamics


@dataclass(frozen=True)
class GrowthFitConfig:
    """完整训练分布上的确定性优化设置。速率上限的单位为 day⁻¹。"""

    ansatz: str
    cap: float = 1.0
    steps: int = 200
    learning_rate: float = 0.02
    joint_strength: float = 1.0
    rate_penalty: float = 0.05

    type_penalty_weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.type_penalty_weights is not None and (
            self.ansatz != 'type_constant' or any(not isfinite(x) or x < 0 for x in self.type_penalty_weights)
        ):
            raise ValueError('Type penalties require nonnegative weights on type_constant rates')
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError('增长优化步数须为正整数')
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError('增长学习率须为有限正数')
        if any(not isfinite(x) or x < 0 for x in (self.joint_strength, self.rate_penalty)):
            raise ValueError('增长损失权重须为有限非负数')


def type_rate_penalty(field, config):
    if config.type_penalty_weights is None and not field.mix_bounded_rates:
        return field.mean.new_zeros(())
    rates = field.cap * torch.tanh(field.score.type_scores / field.cap)
    weights = torch.ones_like(rates) if config.type_penalty_weights is None else rates.new_tensor(config.type_penalty_weights)
    if weights.shape != rates.shape:
        raise ValueError('Expected one penalty weight per type')
    return (weights * rates.square()).mean()


def joint_features(z: Tensor, q: Tensor, frequencies: Tensor, phase: Tensor) -> Tensor:
    """高斯位置核的固定随机特征，与类型线性核取乘积。"""
    position = sqrt(2 / phase.numel()) * (z @ frequencies + phase).cos()
    return (q.unsqueeze(2) * position.unsqueeze(1)).flatten(1)


def growth_location_scale(initial: ParticleState, observed: ParticleState) -> tuple[Tensor, Tensor]:
    positions = torch.cat((initial.z, observed.z))
    mass = 0.5 * torch.cat((initial.weight, observed.weight))
    mean = mass @ positions
    return mean, (mass @ (positions - mean).square()).sqrt().clamp_min(1e-6)


def growth_endpoint_target(target: Snapshot, weight: Tensor, kernel_scales, feature_count, seed):
    if type(feature_count) is not int or feature_count < 1:
        raise ValueError('随机特征数须为正整数')
    q = F.one_hot(target.cell_type, len(target.type_vocab)).to(target.z)
    generator = torch.Generator(device=target.z.device).manual_seed(seed ^ 0x524646)
    frequencies = torch.randn((target.z.shape[1], feature_count), generator=generator,
                              device=target.z.device, dtype=target.z.dtype)
    scales = target.z.new_tensor(kernel_scales)
    frequencies /= scales[torch.arange(feature_count, device=target.z.device) % len(scales)]
    phase = 2 * torch.pi * torch.rand(feature_count, generator=generator,
                                     device=target.z.device, dtype=target.z.dtype)
    return frequencies, phase, weight @ q, weight @ joint_features(target.z, q, frequencies, phase)


def endpoint_terms(weight, q, joint, target_mass, target_joint):
    """返回类型交叉熵和加权联合随机特征均值的平方差。"""
    predicted = (weight @ q).clamp_min(torch.finfo(weight.dtype).tiny)
    composition = -(target_mass * predicted.log()).sum()
    discrepancy = (weight @ joint - target_joint).square().sum()
    return composition, discrepancy


class GrowthEstimator:
    """只由 t=0、1 构建一次路径库，再由 fit 比较多个增长家族。"""

    @torch.no_grad()
    def __init__(self, motion: FittedDynamics, snapshots: tuple[Snapshot, Snapshot],
                 *, seed: int, max_step: float | None = None, feature_count: int = 96,
                 paths_per_source: int = 1) -> None:
        source, target = snapshots
        if (source.time, target.time) != (0, 1):
            raise ValueError('增长拟合仅接受 t=0、1 的训练快照')
        if type(paths_per_source) is not int or paths_per_source < 1:
            raise ValueError('每个源样本的路径数须为正整数')
        motion.check_snapshot(source)
        motion.check_snapshot(target)
        source = replace(source, z=motion.to_work(source.z))
        target = replace(target, z=motion.to_work(target.z))
        self.motion = replace(motion, motion=deepcopy(motion.motion).eval().requires_grad_(False))
        self.max_step = motion.config.max_step if max_step is None else max_step
        initial, observed = map(ParticleState.from_snapshot, (source, target))
        self.mean, self.scale = growth_location_scale(initial, observed)
        frequencies, phase, self.target_mass, self.target_joint = growth_endpoint_target(
            target, observed.weight, motion.kernel_scales, feature_count, seed,
        )
        banks = tuple(
            build_path_bank(initial, target.time, self.motion.motion, self.motion.motion.type_probs,
                            diffusion=motion.config.diffusion, max_step=self.max_step,
                            seed=seed if index == 0 else (seed + index) % (1 << 64))
            for index in range(paths_per_source)
        )
        if paths_per_source == 1:
            self.bank = banks[0]
        else:
            self.bank = PathBank(
                torch.cat([bank.left_z for bank in banks], dim=1),
                torch.cat([bank.left_q for bank in banks], dim=1),
                torch.cat([bank.end_z for bank in banks]),
                torch.cat([bank.end_q for bank in banks]),
                torch.cat([bank.log_weight for bank in banks]) - log(paths_per_source),
                banks[0].dt,
            )
        self.joint = joint_features(self.bank.end_z, self.bank.end_q, frequencies, phase)

    def fit(self, config: GrowthFitConfig, *, on_checkpoint=None) -> FittedDynamics:
        """拟合一个 ansatz。回调收到 (已完成的更新步数, 可预测模型)。"""
        field = BoundedGrowth(config.ansatz, config.cap, self.mean, self.scale, self.bank.end_q.shape[-1])
        field.mix_bounded_rates = self.motion.config.drift == 'type_dissipative' and config.ansatz == 'type_constant'
        history = dict(objective=[], composition_ce=[], joint_mmd_squared=[], rate_variance=[])
        config_motion = replace(self.motion.config, growth_rate_bound=0.0, max_step=self.max_step)
        fitted = replace(self.motion, config=config_motion, growth=field, history=history)
        optimizer = (torch.optim.Adam(field.parameters(), lr=config.learning_rate)
                     if config.cap else None)
        steps = config.steps if optimizer is not None else 0
        for step in range(steps + 1):
            rates = field(self.bank.left_z, self.bank.left_q)
            weights = self.bank.weight(rates)
            composition, joint = endpoint_terms(weights, self.bank.end_q, self.joint,
                                                 self.target_mass, self.target_joint)
            variance = self.bank.relative_variance(rates)
            objective = composition + config.joint_strength * joint + config.rate_penalty * (variance + type_rate_penalty(field, config))
            if not torch.isfinite(objective):
                raise FloatingPointError(f'增长损失在第 {step} 步失去有限性')
            for key, value in zip(history, (objective, composition, joint, variance)):
                history[key].append(float(value.detach()))
            if on_checkpoint is not None:
                on_checkpoint(step, fitted)
            if step < steps:
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                optimizer.step()
        field.eval().requires_grad_(False)
        return fitted
