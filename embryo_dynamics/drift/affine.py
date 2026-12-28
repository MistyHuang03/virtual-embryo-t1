"""自治仿射场 Az+a，A [d,d]、a [d]，在原潜坐标中从零初始化。

借用 Peherstorfer 与 Willcox (2016) 的线性算子形式，用快照分布目标加岭罚项拟合。
没有稳定性约束，线性尾部可以放大外推误差。
"""

from torch import Tensor, nn

from .base import TypedMotion


class AffineMotion(TypedMotion):
    def __init__(self, feature_dim: int, type_count: int, hidden_dim: int) -> None:
        super().__init__(feature_dim, type_count, hidden_dim)
        self.affine = nn.Linear(feature_dim, feature_dim)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, z: Tensor) -> Tensor:
        return self.affine(z)
