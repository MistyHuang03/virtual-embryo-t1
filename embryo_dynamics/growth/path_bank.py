"""冻结运动后复用 Euler–Maruyama 左端点及类型读出。"""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..contracts import ParticleState
from ..solver import simulate


def relative_rate_variance(rates: Tensor, initial_log_weight: Tensor, dt: float) -> Tensor:
    """以每步左端点质量加权，再对全部时间子步取平均。"""
    increments = dt * rates
    integrated = torch.cat((torch.zeros_like(increments[:1]), increments[:-1].cumsum(dim=0)))
    mass = (initial_log_weight + integrated).softmax(dim=1)
    center = (mass * rates).sum(dim=1, keepdim=True)
    return (mass * (rates - center).square()).sum(dim=1).mean()


@dataclass(frozen=True)
class PathBank:
    """同一时间区间的 [S,N,d] 位置、[S,N,K] 类型读出及终点。"""

    left_z: Tensor
    left_q: Tensor
    end_z: Tensor
    end_q: Tensor
    log_weight: Tensor
    dt: float

    def occupation(self) -> Tensor:
        """返回 [N,K] 类型占据积分，类型维之和是模拟时长。"""
        return self.dt * self.left_q.sum(dim=0)

    def weight(self, rates: Tensor) -> Tensor:
        """根据左端点 [S,N] 速率返回终点归一化质量 [N]。"""
        return (self.log_weight + self.dt * rates.sum(dim=0)).softmax(dim=0)

    def relative_variance(self, rates: Tensor) -> Tensor:
        """以每步当前质量加权，返回路径时间平均的相对速率方差。"""
        return relative_rate_variance(rates, self.log_weight, self.dt)


@torch.no_grad()
def build_path_bank(initial, target_time, drift, readout, *, diffusion, max_step, seed,
                    standard_noise=None) -> PathBank:
    """缓存一个时间段。改变运动、读出、步长、起点或随机流时重建。"""
    left_z = []
    dt = []

    def record(z, step):
        left_z.append(z)
        dt.append(step)

    generator = None if standard_noise is not None else torch.Generator(device=initial.z.device).manual_seed(seed)
    end = simulate(initial, (target_time,), drift, diffusion=diffusion, max_step=max_step,
                   generator=generator, standard_noise=standard_noise, observe_step=record)[target_time]
    positions = torch.stack(left_z)
    probs = readout(positions.flatten(0, 1)).reshape(*positions.shape[:2], -1)
    return PathBank(positions, probs, end.z, readout(end.z), initial.log_weight, dt[0])
