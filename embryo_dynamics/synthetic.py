"""生成独立解析快照及已知场。参考分布不调用粒子求解器。"""

from math import log

import torch
from torch import Tensor

from .contracts import Snapshot

GAUSSIAN_DRIFT = (0.6, -0.4)
GAUSSIAN_DIFFUSION = 0.03
GROWTH_GAP = log(2)


def gaussian_moments(time: float, *, diffusion: float = GAUSSIAN_DIFFUSION) -> tuple[Tensor, Tensor]:
    """解析总体均值 [2] 和协方差 [2,2]，时间为自 t=0 起的发育日。"""
    mean = time * torch.tensor(GAUSSIAN_DRIFT, dtype=torch.float64)
    initial_cov = torch.tensor([[0.16, 0.045], [0.045, 0.09]], dtype=torch.float64)
    cov = initial_cov + 2 * diffusion * time * torch.eye(2, dtype=torch.float64)
    return mean, cov


def gaussian_snapshot(
    time: float, count: int, generator: torch.Generator, *, diffusion: float = GAUSSIAN_DIFFUSION,
) -> Snapshot:
    """从该时刻的解析高斯分布独立采样 [N,2]，只有一个合成类型。"""
    mean, cov = gaussian_moments(time, diffusion=diffusion)
    noise = torch.randn((count, 2), dtype=mean.dtype, generator=generator)
    z = mean + noise @ torch.linalg.cholesky(cov).T
    return Snapshot(z, torch.zeros(count, dtype=torch.long), time, "synthetic/gaussian-2d", ("cell",))


def typed_gaussian_snapshot(time: float, count: int, generator: torch.Generator) -> Snapshot:
    """固定阈值规则读出当前粗型，位置演化可引起粗型变化。各时刻独立采样。"""
    z = gaussian_snapshot(time, count, generator).z
    labels = (z[:, 1] >= -0.65).long()
    return Snapshot(z, labels, time, 'synthetic/typed-gaussian-2d', ('below_threshold', 'above_threshold'))


def constant_drift(z: Tensor) -> Tensor:
    """合成高斯算例的已知漂移，单位为潜坐标/发育日。"""
    return z.new_tensor(GAUSSIAN_DRIFT).expand_as(z)


def growth_fraction(duration: float, initial_fraction: float = 0.5) -> float:
    """解析正群体比例。两群的增长率差为 log(2) day⁻¹。"""
    multiplier = 2.0 ** duration
    return initial_fraction * multiplier / (1 - initial_fraction + initial_fraction * multiplier)


def growth_snapshot(time: float, count: int, generator: torch.Generator, *, balanced_start: bool = False) -> Snapshot:
    """独立采样两团固定位置的粒子。t=0 解析验收可用精确等比例起点。"""
    if balanced_start:
        if time != 0 or count % 2:
            raise ValueError("等比例解析起点要求 t=0 和偶数样本量")
        labels = (torch.randperm(count, generator=generator) >= count // 2).long()
    else:
        labels = (torch.rand(count, dtype=torch.float64, generator=generator) < growth_fraction(time)).long()
    z = 0.2 * torch.rand((count, 2), dtype=torch.float64, generator=generator) - 0.1
    z[:, 0] += 2 * labels - 1
    return Snapshot(z, labels, time, "synthetic/relative-growth-2d", ("negative", "positive"))


def zero_drift(z: Tensor) -> Tensor:
    """稳定群体的零漂移 [N,2]。"""
    return torch.zeros_like(z)


def group_growth_rate(z: Tensor) -> Tensor:
    """根据第一坐标所属的固定团读取各粒子的已知增长率 [N]。"""
    return ((z[:, 0] > 0).to(z.dtype) - 0.5) * GROWTH_GAP
