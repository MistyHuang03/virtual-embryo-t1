"""相对增长及旧版漂移类的导入入口。公式见 docs/model.md。"""

import torch
from torch import Tensor, nn

from .drift.base import TypedMotion
from .drift.bounded_local import LocalMotion
from .drift.mlp import Motion


class RelativeGrowth(nn.Module):
    """每个粗型一个零初始化参数，读出以发育日为单位的相对增长。"""

    def __init__(self, rate_bound: float, reference_mass: Tensor) -> None:
        super().__init__()
        self.rate_bound = rate_bound
        self.logits = nn.Parameter(torch.zeros_like(reference_mass))
        self.register_buffer('reference_mass', reference_mass)

    def type_rates(self) -> Tensor:
        """GROW-01。对 [K] 有界系数减去同一个训练参考平均值。"""
        rates = self.rate_bound * self.logits.tanh()
        return rates - self.reference_mass @ rates

    def forward(self, type_probs: Tensor) -> Tensor:
        """当前类型概率 [N,K] 混合的相对速率 [N]，单位 day⁻¹。"""
        return type_probs @ self.type_rates()
