"""固定硬类型路径上，按相对速率可行域核查 G1 的一阶收敛。"""

from dataclasses import replace
from math import isfinite

import torch
from torch import Tensor

from .estimate import GrowthEstimator, GrowthFitConfig, endpoint_terms
from .registry import BoundedGrowth


def fit_converged_type_constant(
    estimator: GrowthEstimator,
    config: GrowthFitConfig,
    *,
    initial_rates: Tensor | None = None,
    max_updates: int = 250,
    gradient_tolerance: float | None = None,
):
    """直接优化有界类型速率，再转换成相同的 G1 tanh checkpoint。

    initial_rates 是限幅后的速率。收敛检验使用速率空间的投影梯度，
    使 tanh 接近饱和时的低 score 梯度不能误报收敛。
    config 的 Adam 步数与学习率只适用于原 fit 入口。
    """
    if config.ansatz != 'type_constant' or not isfinite(config.cap) or config.cap <= 0:
        raise ValueError('收敛拟合需要有限正上限的 G1')
    if type(max_updates) is not int or max_updates < 1:
        raise ValueError('max_updates 须为正整数')
    bank = estimator.bank
    q = bank.left_q
    if not (((q == 0) | (q == 1)).all() and (q.sum(-1) == 1).all()):
        raise ValueError('按类型停留时间拟合只支持硬类型路径')

    dtype_epsilon = torch.finfo(q.dtype).eps
    tolerance = max(1e-8, 8 * dtype_epsilon) if gradient_tolerance is None else gradient_tolerance
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError('gradient_tolerance 须为有限正数')
    # 保证 atanh 可逆，物理边界与实际速率上限的差仅为若干浮点单位。
    bound = config.cap * (1 - 8 * dtype_epsilon)
    rates = q.new_zeros(q.shape[-1]) if initial_rates is None else initial_rates.detach().to(q)
    if rates.shape != (q.shape[-1],) or not rates.isfinite().all() or (rates.abs() > config.cap).any():
        raise ValueError('initial_rates 须为上限以内的有限类型速率向量')
    rates = rates.clamp(-bound, bound)
    occupation = bank.occupation()

    def terms_at(point):
        weight = (bank.log_weight + occupation @ point).softmax(0)
        ce, joint = endpoint_terms(weight, bank.end_q, estimator.joint,
                                   estimator.target_mass, estimator.target_joint)
        variance = bank.relative_variance(q @ point) if config.rate_penalty else ce.new_zeros(())
        objective = ce + config.joint_strength * joint + config.rate_penalty * variance
        return objective, ce, joint, variance

    history = dict(objective=[], composition_ce=[], joint_mmd_squared=[], rate_variance=[],
                   rate_gradient_inf=[], projected_gradient_inf=[])
    step_size = 1.0
    previous_rates = previous_gradient = None
    for iteration in range(max_updates + 1):
        rates = rates.detach().requires_grad_()
        terms = terms_at(rates)
        gradient, = torch.autograd.grad(terms[0], rates)
        with torch.no_grad():
            if not terms[0].isfinite() or not gradient.isfinite().all():
                raise FloatingPointError('有界增长拟合出现非有限 loss 或梯度')
            projected = rates - (rates - gradient).clamp(-bound, bound)
            measured_terms = terms
            if not config.rate_penalty:
                measured_terms = (*terms[:3], bank.relative_variance(q @ rates))
            measurements = (*measured_terms, gradient.abs().max(), projected.abs().max())
            for values, measurement in zip(history.values(), measurements, strict=True):
                values.append(float(measurement))
            if history['projected_gradient_inf'][-1] <= tolerance:
                break
            if iteration == max_updates:
                raise RuntimeError(f'有界增长拟合未收敛，投影梯度 {history["projected_gradient_inf"][-1]:.3g}')

            # 用连续两点估计局部步长，再按实际目标做投影与回溯。
            if previous_rates is not None:
                displacement = rates - previous_rates
                curvature = displacement @ (gradient - previous_gradient)
                if curvature > 0:
                    step_size = min(1e4, max(1e-4, float((displacement @ displacement) / curvature)))
            previous_rates, previous_gradient = rates.detach(), gradient
            roundoff = dtype_epsilon * max(1, abs(float(terms[0]))) * 4
            for _ in range(45):
                trial = (rates - step_size * gradient).clamp(-bound, bound)
                upper = terms[0] + 1e-4 * (gradient @ (trial - rates)) + roundoff
                if terms_at(trial)[0] <= upper:
                    rates = trial
                    break
                step_size *= 0.5
            else:
                raise RuntimeError('有界增长拟合的线搜索未找到可接受的更新')

    field = BoundedGrowth(config.ansatz, config.cap, estimator.mean, estimator.scale, q.shape[-1])
    with torch.no_grad():
        field.score.type_scores.copy_(config.cap * (rates / config.cap).atanh())
    motion_config = replace(estimator.motion.config, growth_rate_bound=0.0, max_step=estimator.max_step)
    return replace(estimator.motion, config=motion_config, growth=field.eval().requires_grad_(False), history=history)
