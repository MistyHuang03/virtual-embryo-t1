"""GMR 的无记忆条件仿射场，借用 Calinon et al. (2009) Eq. (5), (7)。

四个专家各有 [d,d] 矩阵和 [d] 截距，门控有 [d] 均值、对角方差与一项 logit。
共 4(d²+3d+1) 个漂移参数。门控只根据 t=0、1 的位置、质量初始化，参数通过
积分后的快照分布损失联合学习。类型读出独立于门控。速度单位为潜坐标/日。
场至多线性增长。门控导数与专家斜率都进入 Jacobian，ODE/SDE 均无耗散保证。
"""

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..geometry import anchor_geometry
from .base import TypedMotion


EXPERTS = 4
VARIANCE_FLOOR = 1e-4


class _GMR(TypedMotion):
    def __init__(self, feature_dim: int, type_count: int, hidden_dim: int) -> None:
        super().__init__(feature_dim, type_count, hidden_dim)
        self.expert_bias = nn.Parameter(torch.zeros(EXPERTS, feature_dim))
        self.centers = nn.Parameter(torch.zeros(EXPERTS, feature_dim))
        self.raw_variance = nn.Parameter(torch.zeros(EXPERTS, feature_dim))
        self.mixture_logits = nn.Parameter(torch.zeros(EXPERTS))

    def variance(self) -> Tensor:
        return F.softplus(self.raw_variance) + VARIANCE_FLOOR

    def gate_weights(self, z: Tensor) -> Tensor:
        """用对角 Gaussian 的 log 密度做稳定 softmax，返回 [N,4]。"""
        variance = self.variance()
        residual = z[:, None, :] - self.centers
        log_density = -0.5 * (residual.square() / variance + variance.log()).sum(dim=-1)
        return (log_density + self.mixture_logits).softmax(dim=1)

    def forward(self, z: Tensor) -> Tensor:
        """J_b 同时含 Σ h_m A_m 和 Σ (A_m z+a_m) ∇h_mᵀ。"""
        experts = (z @ self.expert_matrices().flatten(0, 1).T).reshape(-1, EXPERTS, z.shape[1]) + self.expert_bias
        return (self.gate_weights(z).unsqueeze(-1) * experts).sum(dim=1)

    def initialize(self, z: Tensor, mass: Tensor, displacement: Tensor | None) -> None:
        """只用合并训练快照，以带权 Lloyd 分配初始化位置混合。"""
        anchors, _, _ = anchor_geometry(z, mass, EXPERTS, 1.0, 1.0)
        centers = anchors[torch.arange(EXPERTS, device=z.device) % len(anchors)]
        for _ in range(5):
            assignment = torch.cdist(z, centers).argmin(dim=1)
            weights = F.one_hot(assignment, EXPERTS).to(z.dtype) * mass[:, None]
            totals = weights.sum(dim=0)
            means = (weights.T @ z) / totals.clamp_min(1e-12)[:, None]
            centers = torch.where(totals[:, None] > 0, means, centers)

        residual = (z[:, None, :] - centers).square()
        per_gate = (weights[:, :, None] * residual).sum(dim=0) / totals.clamp_min(1e-12)[:, None]
        fallback = mass @ (z - mass @ z).square()
        scale = torch.where(totals[:, None] > 0, per_gate, fallback).clamp_min(VARIANCE_FLOOR)
        self.centers.copy_(centers)
        self.raw_variance.copy_(scale + (-torch.expm1(-scale)).log())
        self.mixture_logits.copy_(totals.clamp_min(1e-6).log())
        if displacement is not None:
            self.expert_bias.copy_(displacement.expand_as(self.expert_bias))


class GMRAffine(_GMR):
    def __init__(self, feature_dim: int, type_count: int, hidden_dim: int) -> None:
        super().__init__(feature_dim, type_count, hidden_dim)
        self.expert_matrix = nn.Parameter(torch.zeros(EXPERTS, feature_dim, feature_dim))

    def expert_matrices(self) -> Tensor:
        return self.expert_matrix


class GMRDissipative(_GMR):
    """保持独立截距和位置门控，并对每个专家保证 sym(A) ≼ −κI。"""

    def __init__(self, feature_dim: int, type_count: int, hidden_dim: int, kappa: float) -> None:
        super().__init__(feature_dim, type_count, hidden_dim)
        self.kappa = kappa
        self.register_buffer('identity', torch.eye(feature_dim), persistent=False)
        self.rotation = nn.Parameter(torch.zeros(EXPERTS, feature_dim, feature_dim))
        self.factor = nn.Parameter(0.01 * self.identity.repeat(EXPERTS, 1, 1))

    def expert_matrices(self) -> Tensor:
        return (self.rotation - self.rotation.mT
                - self.factor @ self.factor.mT - self.kappa * self.identity)

    def initialize(self, z: Tensor, mass: Tensor, displacement: Tensor | None) -> None:
        super().initialize(z, mass, displacement)
        # 共同初始矩阵下，在训练质心匹配原 GMR 的速度。
        self.expert_bias.sub_(self.expert_matrices() @ (mass @ z))
