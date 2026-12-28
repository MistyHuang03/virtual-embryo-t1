"""从非配对训练快照估计局部或整体位移。"""

import torch

from .base import TypedMotion


class EndpointMotion(TypedMotion):
    """速度在每次独立 rollout 的起点估计一次，跨全部请求时间沿用。"""

    freeze_velocity = True


class Translation(EndpointMotion):
    def __init__(self, feature_dim, type_count, hidden_dim):
        super().__init__(feature_dim, type_count, hidden_dim)
        self.register_buffer('velocity', torch.zeros(feature_dim))

    def fit_endpoints(self, x, wx, y, wy, config):
        self.velocity.copy_(wy @ y - wx @ x)

    def forward(self, z):
        return self.velocity.expand_as(z)


class LocalOT(EndpointMotion):
    """二次成本的平衡熵正则 OT，以终点条件下的平均前驱估计一日位移。"""

    def __init__(self, feature_dim, type_count, hidden_dim, size=0):
        super().__init__(feature_dim, type_count, hidden_dim)
        self.register_buffer('endpoints', torch.zeros(size, feature_dim))
        self.register_buffer('displacements', torch.zeros(size, feature_dim))
        self.register_buffer('log_mass', torch.zeros(size))
        self.register_buffer('bandwidth', torch.ones(()))
        self.register_buffer('marginal_error', torch.zeros(()))

    def fit_endpoints(self, x, wx, y, wy, config):
        x, wx = x[wx > 0].double(), wx[wx > 0].double()
        y, wy = y[wy > 0].double(), wy[wy > 0].double()
        wx, wy = wx / wx.sum(), wy / wy.sum()
        # 中心平移只给平方成本增加行、列常数，因此不改变平衡 OT 耦合。
        centered_x, centered_y = x - wx @ x, y - wy @ y
        log_kernel = -torch.cdist(centered_x, centered_y).square() / config.sinkhorn_epsilon
        log_x, log_y = wx.log(), wy.log()
        right = torch.zeros_like(wy)
        for iteration in range(500):
            left = log_x - torch.logsumexp(log_kernel + right, dim=1)
            right = log_y - torch.logsumexp(log_kernel + left[:, None], dim=0)
            if (iteration + 1) % 10 == 0:
                plan = (left[:, None] + log_kernel + right).exp()
                error = max((plan.sum(1) - wx).abs().sum(), (plan.sum(0) - wy).abs().sum())
                if error <= 1e-5:
                    break
        else:
            raise ValueError(f'OT 边际 L1 残差 {float(error):.3g} 超过 1e-5，请检查 epsilon 和坐标尺度')
        self.endpoints = y.to(self.endpoints)
        self.displacements = (y - (plan.T @ x) / plan.sum(0)[:, None]).to(self.displacements)
        self.log_mass = log_y.to(self.log_mass)
        spread = (wy @ centered_y.square().mean(dim=1)).sqrt().clamp_min(1e-6)
        self.bandwidth.copy_(config.bandwidth_multiple * spread)
        self.marginal_error.copy_(error)

    def forward(self, z):
        """按目标观测质量与高斯核平滑训练终点的位移，分块限制预测内存。"""
        velocities = []
        for points in z.split(256):
            offsets = torch.cdist(points, self.endpoints).square()
            logits = self.log_mass - offsets / (2 * self.bandwidth.square())
            velocities.append(logits.softmax(1) @ self.displacements)
        return torch.cat(velocities)
