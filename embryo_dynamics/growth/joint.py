"""用 t=0、1 的非配对快照联合微调漂移与有界增长。"""

from copy import deepcopy
from dataclasses import replace
from functools import partial
from math import isfinite

import torch
import torch.nn.functional as F

from ..contracts import ParticleState, Snapshot
from ..losses import conditional_feature_mmd_squared, conditional_reliability
from ..solver import simulate, target_schedule
from ..train import FittedDynamics
from .estimate import GrowthFitConfig, endpoint_terms, growth_endpoint_target, growth_location_scale, joint_features, type_rate_penalty
from .path_bank import relative_rate_variance
from .registry import BoundedGrowth


def fit_joint_growth(
    initial: FittedDynamics,
    snapshots: tuple[Snapshot, Snapshot],
    growth_config: GrowthFitConfig,
    *,
    seed: int,
    drift_learning_rate: float = 3e-4,
    max_step: float | None = None,
    feature_count: int = 96,
    optimizer_name: str = 'adam',
    drift_weight_decay: float = 0.0,
    decay_steps: tuple[int, ...] = (),
    decay_factor: float = 0.35,
    on_checkpoint=None,
) -> FittedDynamics:
    """在共同随机流下，每次用当前漂移重新模拟并同时反传位置和质量。

    从固定运动或同家族增长模型起步。减小漂移学习率可限制微调幅度，
    为零时可复用同一目标跑仅增长对照。G0 可用于仅漂移对照。
    类型读出的参数冻结，保留它对位置的导数。回调接收已更新步数与当前模型。
    """
    source, target = snapshots
    if (source.time, target.time) != (0, 1):
        raise ValueError('联合拟合仅接受 t=0、1 的训练快照')
    if not isfinite(drift_learning_rate) or drift_learning_rate < 0:
        raise ValueError('漂移学习率须为有限非负数')
    if optimizer_name not in ('adam', 'adamw'):
        raise ValueError('优化器须为 adam 或 adamw')
    if (not isfinite(drift_weight_decay) or drift_weight_decay < 0
            or (optimizer_name == 'adam' and drift_weight_decay)):
        raise ValueError('漂移权重衰减须为有限非负数，只用于 AdamW')
    if (any(type(step) is not int or not 0 < step < growth_config.steps for step in decay_steps)
            or tuple(sorted(set(decay_steps))) != decay_steps or not 0 < decay_factor < 1):
        raise ValueError('降学习率步数须严格递增且在预算内，系数须在 (0,1)')
    initial.check_snapshot(source)
    initial.check_snapshot(target)
    source = replace(source, z=initial.to_work(source.z))
    target = replace(target, z=initial.to_work(target.z))
    max_step = initial.config.max_step if max_step is None else max_step
    _, _, dt = target_schedule(source.time, (target.time,), max_step)[0]
    motion = deepcopy(initial.motion).eval().requires_grad_(drift_learning_rate > 0)
    motion.type_readout.requires_grad_(False)
    if initial.config.freeze_dissipative_factor:
        motion.factor.requires_grad_(False)
    drift_params = [parameter for parameter in motion.parameters() if parameter.requires_grad]

    with torch.no_grad():
        state, observed = map(ParticleState.from_snapshot, (source, target))
        state = replace(state, z=state.z.detach(), log_weight=state.log_weight.detach())
        frequencies, phase, target_mass, target_joint = growth_endpoint_target(
            target, observed.weight, initial.kernel_scales, feature_count, seed,
        )
        if initial.config.shape_strength:
            labels = F.one_hot(target.cell_type, len(target.type_vocab)).to(target.z)
            reliability = conditional_reliability(observed.weight[:, None] * labels, initial.config.shape_min_ess)
        if initial.growth is None:
            mean, scale = growth_location_scale(state, observed)
            field = BoundedGrowth(growth_config.ansatz, growth_config.cap, mean, scale, len(target.type_vocab))
        else:
            old = initial.growth
            if not isinstance(old, BoundedGrowth) or (old.name, old.cap) != (growth_config.ansatz, growth_config.cap):
                raise ValueError('联合微调需要同家族同上限的增长初值或零增长运动模型')
            field = deepcopy(old)
    field.mix_bounded_rates = initial.config.drift == 'type_dissipative' and growth_config.ansatz == 'type_constant'
    field.requires_grad_(True)
    growth_params = list(field.parameters())
    groups = []
    if drift_params:
        groups.append(dict(params=drift_params, lr=drift_learning_rate, weight_decay=drift_weight_decay))
    if growth_params:
        groups.append(dict(params=growth_params, lr=growth_config.learning_rate, weight_decay=0.0))
    optimizer_class = torch.optim.AdamW if optimizer_name == 'adamw' else torch.optim.Adam
    optimizer = optimizer_class(groups) if groups else None
    steps = growth_config.steps if optimizer is not None else 0
    history = dict(objective=[], composition_ce=[], joint_mmd_squared=[], rate_variance=[],
                   drift_gradient_norm=[], growth_gradient_norm=[])
    if initial.config.shape_strength:
        history['conditional_mmd_squared'] = []
    fitted = replace(initial, motion=motion, growth=field, history=history,
                     config=replace(initial.config, max_step=max_step, growth_rate_bound=0.0))
    q0 = None
    drift_field = motion
    if initial.config.train_with_source_type:
        q0 = F.one_hot(source.cell_type, len(source.type_vocab)).to(source.z)
        drift_field = partial(motion, q=q0)
    moving = initial.config.dissipative_center_mode == 'moving'
    if moving:
        origin = motion.source_centers(source.z, state.weight, source.cell_type, training=True)
        drift_field = motion.moving_field(origin, q0)

    for step in range(steps + 1):
        path_rates = []

        def growth_at(position):
            rates = fitted.working_growth_rate(position, q0)
            path_rates.append(rates)
            return rates

        rng = torch.Generator(device=state.z.device).manual_seed(seed)
        endpoint = simulate(state, (target.time,), drift_field, growth_rate=growth_at if growth_params else None,
                            drift_with_time=moving, diffusion=fitted.config.diffusion,
                            max_step=max_step, generator=rng)[target.time]
        q = motion.type_probs(endpoint.z)
        features = joint_features(endpoint.z, q, frequencies, phase)
        composition, joint = endpoint_terms(endpoint.weight, q, features, target_mass, target_joint)
        variance = (relative_rate_variance(torch.stack(path_rates), state.log_weight, dt)
                    if path_rates else joint.new_zeros(()))
        objective = composition + growth_config.joint_strength * joint + growth_config.rate_penalty * (variance + type_rate_penalty(field, growth_config))
        if initial.config.drift == 'type_dissipative':
            objective = objective + initial.config.proxy_strength * motion.proxy_penalty()
        if fitted.config.shape_strength:
            shape = conditional_feature_mmd_squared(
                endpoint.weight @ features, endpoint.weight @ q, target_joint, target_mass, reliability,
            )
            objective = objective + fitted.config.shape_strength * shape
            history['conditional_mmd_squared'].append(float(shape.detach()))
        if not objective.isfinite():
            raise FloatingPointError(f'联合损失在第 {step} 步失去有限性')
        for key, value in (('objective', objective), ('composition_ce', composition),
                           ('joint_mmd_squared', joint), ('rate_variance', variance)):
            history[key].append(float(value.detach()))
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
        for parameters, name in ((drift_params, 'drift_gradient_norm'), (growth_params, 'growth_gradient_norm')):
            grads = [p.grad.flatten() for p in parameters if p.grad is not None]
            norm = float(torch.linalg.vector_norm(torch.cat(grads))) if grads else 0.0
            if not isfinite(norm):
                raise FloatingPointError(f'{name} 在第 {step} 步失去有限性')
            history[name].append(norm)
        if on_checkpoint is not None:
            on_checkpoint(step, fitted)
        if step < steps:
            if step in decay_steps:
                for group in optimizer.param_groups:
                    group['lr'] *= decay_factor
            optimizer.step()

    for module in (motion, field):
        module.zero_grad(set_to_none=True)
        module.eval().requires_grad_(False)
    return fitted
