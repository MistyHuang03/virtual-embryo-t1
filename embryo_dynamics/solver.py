"""在同一潜坐标中推进粒子位置和相对质量。公式见 docs/model.md。"""

from collections.abc import Callable, Iterable
from math import ceil, isfinite, sqrt

import torch
from torch import Tensor

from .contracts import ParticleState

Field = Callable[[Tensor], Tensor]


def target_schedule(source_time: float, target_times: Iterable[float], max_step: float) -> list[tuple[float, int, float]]:
    """为每个目标发育日返回 (目标时刻, 步数, 子步长)。目标必须严格递增。"""
    if not isfinite(source_time) or not isfinite(max_step) or max_step <= 0:
        raise ValueError("起始时间须有限，max_step 须为有限正数")
    schedule = []
    for target in target_times:
        target = float(target)
        if not isfinite(target) or target <= source_time:
            raise ValueError("target_times 必须有限、严格递增且晚于起始时间")
        interval = target - source_time
        step_ratio = interval / max_step
        if not isfinite(step_ratio):
            raise ValueError("时间区间与 max_step 的比值必须有限")
        steps = max(1, ceil(step_ratio))
        schedule.append((target, steps, interval / steps))
        source_time = target
    if not schedule:
        raise ValueError("需要至少一个预测时刻")
    return schedule


def update_log_weights(log_weight: Tensor, growth_rate: Tensor, dt: float) -> Tensor:
    """GROW-01。以起点增长率 [N]（day⁻¹）积分，返回相对对数质量 [N]。"""
    next_log_weight = log_weight + dt * growth_rate
    # 全粒子共用归一化常数，保留群体之间的相对质量和梯度。
    return next_log_weight - torch.logsumexp(next_log_weight, dim=0)


def simulate(
    initial: ParticleState,
    target_times: Iterable[float],
    drift: Field | Callable[[Tensor, float], Tensor],
    *,
    growth_rate: Field | None = None,
    diffusion: float = 0.0,
    max_step: float = 0.05,
    generator: torch.Generator | None = None,
    standard_noise: Tensor | None = None,
    observe_step: Callable[[Tensor, float], None] | None = None,
    drift_with_time: bool = False,
) -> dict[float, ParticleState]:
    """MOVE-01 + GROW-01。一次推进并保存各目标发育日的状态。

    drift(z) 返回 [N,d] 潜单位/日，growth_rate(z) 返回 [N] 日⁻¹。
    diffusion 为常量各向同性 D，单位为潜单位²/日。扩散使用显式 generator，
    或由 standard_noise 提供每步的标准正态 [steps,N,d]，用于耦合和梯度诊断。
    位置和质量保留梯度，输出行序保持不变。observe_step(z, dt) 可读取每个左端点和子步长。
    """
    schedule = target_schedule(initial.time, target_times, max_step)
    if not isfinite(diffusion) or diffusion < 0:
        raise ValueError("diffusion 必须为有限非负数")
    if diffusion > 0 and (generator is None) == (standard_noise is None):
        raise ValueError("启用扩散时须提供 generator 或 standard_noise，二者择一")
    z, log_weight = initial.z, initial.log_weight
    if standard_noise is not None:
        expected_shape = (sum(steps for _, steps, _ in schedule), *z.shape)
        if standard_noise.shape != expected_shape or standard_noise.dtype != z.dtype or standard_noise.device != z.device:
            raise ValueError("standard_noise 必须为 [steps,N,d] 且与 z 同 dtype、同设备")

    fixed_velocity = drift(z) if not drift_with_time and getattr(drift, 'freeze_velocity', False) else None
    outputs = {}
    noise_index = 0
    segment_start = initial.time
    for target, steps, dt in schedule:
        # PDE 的扩散系数为 D，单步 Brownian 位移方差为 2D dt。
        noise_scale = sqrt(2 * diffusion * dt)
        for step in range(steps):
            if observe_step is not None:
                observe_step(z, dt)
            if growth_rate is not None:
                rates = growth_rate(z)
                if rates.shape != log_weight.shape or rates.dtype != z.dtype or rates.device != z.device:
                    raise ValueError("growth_rate(z) 须返回 [N]，且保留 z 的 dtype 和 device")
                log_weight = update_log_weights(log_weight, rates, dt)
            if drift_with_time:
                velocity = drift(z, segment_start - initial.time + step * dt)
            else:
                velocity = fixed_velocity if fixed_velocity is not None else drift(z)
            if velocity.shape != z.shape or velocity.dtype != z.dtype or velocity.device != z.device:
                raise ValueError("drift(z) 须返回与 z 同形状、同 dtype、同 device 的张量")
            z = z + dt * velocity
            if diffusion > 0:
                noise = standard_noise[noise_index] if standard_noise is not None else torch.randn(
                    z.shape, dtype=z.dtype, device=z.device, generator=generator,
                )
                z = z + noise_scale * noise
                noise_index += 1
        outputs[target] = ParticleState(z, log_weight, target, initial.branch)
        segment_start = target
    return outputs
