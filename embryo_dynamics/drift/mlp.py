"""仿射主干 + Neural ODE 式残差，z [N,d] 与 q(z) [N,K] 共同进入残差。

末层和主干从零初始化，权重由快照损失训练。仿射尾部可产生无界速度。
参考 Chen et al. (2018)，这里只借用可微向量场表示。
"""

import torch
from torch import Tensor, nn

from .base import TypedMotion


ACTIVATIONS = {'silu': nn.SiLU, 'tanh': nn.Tanh}


class Motion(TypedMotion):
    """在固定潜坐标中计算 q(k|z) 和每日漂移 b(z)。"""

    def __init__(self, feature_dim: int, type_count: int, hidden_dim: int, activation: str = 'silu') -> None:
        super().__init__(feature_dim, type_count, hidden_dim)
        activation_layer = ACTIVATIONS[activation]
        self.affine = nn.Linear(feature_dim, feature_dim)
        self.residual = nn.Sequential(
            nn.Linear(feature_dim + type_count, hidden_dim), activation_layer(),
            nn.Linear(hidden_dim, hidden_dim), activation_layer(), nn.Linear(hidden_dim, feature_dim),
        )
        for layer in (self.affine, self.residual[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, z: Tensor) -> Tensor:
        """自治漂移 [N,d]，单位为输入潜坐标/发育日。"""
        return self.affine(z) + self.residual(torch.cat((z, self.type_probs(z)), dim=-1))
