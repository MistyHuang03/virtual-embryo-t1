"""G0–G2 自主增长场。位置与类型的最后一维为 d、K；前置维度输出一个速率。"""

from math import isfinite

import torch
from torch import Tensor, nn


class ZeroScore(nn.Module):
    """G0。所有状态的增长优势相同，无参数。"""

    def forward(self, x: Tensor, type_probs: Tensor) -> Tensor:
        return x.new_zeros(x.shape[:-1])


class TypeConstantScore(nn.Module):
    """G1。a·q，K 个系数。对类型常数增长做冻结软类型读出扩展。"""

    def __init__(self, feature_dim: int, type_count: int) -> None:
        super().__init__()
        self.type_scores = nn.Parameter(torch.zeros(type_count))

    def forward(self, x: Tensor, type_probs: Tensor) -> Tensor:
        return type_probs @ self.type_scores


class TypeLinearScore(TypeConstantScore):
    """G2。a·q+w·x，K+d 个系数。在类型项中加入共享线性状态效应。"""

    def __init__(self, feature_dim: int, type_count: int) -> None:
        super().__init__(feature_dim, type_count)
        self.feature_scores = nn.Parameter(torch.zeros(feature_dim))

    def forward(self, x: Tensor, type_probs: Tensor) -> Tensor:
        return super().forward(x, type_probs) + x @ self.feature_scores


GROWTH_SCORES = {
    'zero_relative': ZeroScore,
    'type_constant': TypeConstantScore,
    'type_linear': TypeLinearScore,
}


class BoundedGrowth(nn.Module):
    """以发育日为单位返回未中心化的有符号速率 R tanh(h/R)。

    固定训练标准化缓冲区只用于共享状态项。先混合软类型 score，再限幅。
    相对质量由求解器全局归一化，当前参数化只估计状态间的增长差。
    """

    def __init__(self, name: str, cap: float, mean: Tensor, scale: Tensor, type_count: int) -> None:
        super().__init__()
        if name not in GROWTH_SCORES:
            raise ValueError(f'未知增长 ansatz：{name}')
        if not isfinite(cap) or (cap != 0 if name == 'zero_relative' else cap <= 0):
            raise ValueError('zero_relative 的上限须为零，其余增长场须为有限正数')
        self.mix_bounded_rates = False
        self.name = name
        self.cap = cap
        self.register_buffer('mean', mean.detach().clone())
        self.register_buffer('scale', scale.detach().clone())
        score = GROWTH_SCORES[name]
        self.score = (score() if name == 'zero_relative' else score(mean.numel(), type_count)).to(mean)

    def forward(self, z: Tensor, type_probs: Tensor) -> Tensor:
        if self.cap == 0:
            return self.score(z, type_probs)
        if self.mix_bounded_rates:
            rates = self.cap * torch.tanh(self.score.type_scores / self.cap)
            return type_probs @ rates
        x = (z - self.mean) / self.scale
        return self.cap * torch.tanh(self.score(x, type_probs) / self.cap)
