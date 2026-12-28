"""归一化 Gaussian 门控（Nadaraya, 1964）混合 M 个可学习速度 [M,d]。

中心 [M,d] 和公共标量带宽由训练快照确定，训练中固定。速度可从零或训练均值
位移初始化。凸组合保持逐粒子的欧氏范数上界，远区仍可能沿固定方向移动。
"""

import torch
from torch import Tensor, nn

from .base import TypedMotion


class LocalMotion(TypedMotion):
    """DRIFT-01。用训练锚点和有限锚点速度读出自治漂移。"""

    def __init__(self, anchors: Tensor, bandwidth: Tensor, speed_limit: Tensor,
                 type_count: int, hidden_dim: int) -> None:
        super().__init__(anchors.shape[1], type_count, hidden_dim)
        if not all(bool(torch.isfinite(v) & (v > 0)) for v in (bandwidth, speed_limit)):
            raise ValueError('带宽与速度上界须为有限正数')
        self.register_buffer('anchors', anchors)
        self.register_buffer('bandwidth', bandwidth)
        self.register_buffer('speed_limit', speed_limit)
        self.raw_velocity = nn.Parameter(torch.zeros_like(anchors))

    def anchor_velocity(self) -> Tensor:
        return self.speed_limit * self.raw_velocity * (1 + self.raw_velocity.square().sum(1, keepdim=True)).rsqrt()

    def gate_weights(self, z: Tensor) -> Tensor:
        """从 [N,d] 返回 [N,M] 归一化 Gaussian 权重。消去共享的状态平方项。"""
        offsets = self.anchors - self.anchors[0]
        logits = ((z - self.anchors[0]) @ offsets.T - offsets.square().sum(1) / 2) / self.bandwidth.square()
        # softmax 使用移位指数归一化，等价于先减每行的 log-sum-exp。
        return logits.softmax(dim=1)

    def forward(self, z: Tensor) -> Tensor:
        return self.gate_weights(z) @ self.anchor_velocity()
