"""泄漏与 logistic 向量场，借用 Funahashi & Nakamura (1992) Eq. (5), (8)。

b(z)=-λz+A sigmoid(Bz+θ)，A [d,H] 无偏置，B [H,d]，θ [H]，λ 为正标量。
共有 (2d+1)H+1 个漂移参数。混合项的 ODE 状态最终有界，速度可无界。
零增长与固定扩散的 SDE 可控制二阶矩。类型读出独立于漂移，参数由 t=0、1
非配对快照经积分后的分布损失学习。输出单位为潜坐标/日。
"""

from math import expm1, log

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .base import TypedMotion


LEAK_FLOOR = 1e-4
INITIAL_LEAK = 0.05


class LeakySigmoidField(TypedMotion):
    def __init__(self, feature_dim: int, type_count: int, hidden_dim: int) -> None:
        super().__init__(feature_dim, type_count, hidden_dim)
        self.input = nn.Linear(feature_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, feature_dim, bias=False)
        nn.init.zeros_(self.output.weight)
        self.raw_leak = nn.Parameter(torch.tensor(log(expm1(INITIAL_LEAK - LEAK_FLOOR))))

    def leak(self) -> Tensor:
        return F.softplus(self.raw_leak) + LEAK_FLOOR

    def forward(self, z: Tensor) -> Tensor:
        return self.output(self.input(z).sigmoid()) - self.leak() * z

    def initialize(self, z: Tensor, mass: Tensor, displacement: Tensor | None) -> None:
        """可选用训练质心的最小范数输出权重匹配平均位移。"""
        if displacement is not None:
            center = mass @ z
            features = self.input(center).sigmoid()
            drive = displacement + self.leak() * center
            self.output.weight.copy_(drive[:, None] * (features / features.square().sum()))
