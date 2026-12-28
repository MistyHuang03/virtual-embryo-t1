"""LOSS-01。带权 debiased Sinkhorn 和多尺度联合 MMD。见 docs/model.md。"""

from math import isfinite, log

import torch
from torch import Tensor


def _squared_distance(x: Tensor, y: Tensor) -> Tensor:
    # 先求坐标差，避免远离原点时由平方和相减丢失局部距离。
    return torch.cdist(x, y, compute_mode='donot_use_mm_for_euclid_dist').square()


def _entropic_cost(cost: Tensor, weight_x: Tensor, weight_y: Tensor, epsilon: float, iterations: int,
                   allow_kernel: bool = False) -> Tensor:
    # 用对数域平衡耦合。零权重点位于支撑外，跳过其 log，保留正质量梯度。
    active_x, active_y = weight_x > 0, weight_y > 0
    cost = cost[active_x][:, active_y]
    wx, wy = weight_x[active_x], weight_y[active_y]
    kernel = -cost / epsilon
    # In moderate working coordinates these are the exponentials of the log
    # updates below. Matvecs avoid a dense autograd tape for every iteration.
    if allow_kernel and kernel.detach().amin() > log(torch.finfo(cost.dtype).tiny) / 8:
        k = kernel.exp()
        v = torch.ones_like(wy)
        for _ in range(iterations):
            u = (k @ (wy * v)).reciprocal()
            v = (k.T @ (wx * u)).reciprocal()
        return epsilon * (wx @ u.log() + wy @ v.log())
    log_x, log_y = wx.log(), wy.log()
    potential_y = torch.zeros_like(wy)
    for _ in range(iterations):
        potential_x = -torch.logsumexp(kernel + (log_y + potential_y)[None, :], dim=1)
        potential_y = -torch.logsumexp(kernel + (log_x + potential_x)[:, None], dim=0)
    # 末次迭代令列边际为 wy，总耦合质量为 1。对偶中的指数项与常数抵消。
    return epsilon * (wx @ potential_x + wy @ potential_y)


def sinkhorn_divergence(
    x: Tensor, wx: Tensor, y: Tensor, wy: Tensor, *, epsilon: float, iterations: int, normalize_by_dim: bool = False,
) -> Tensor:
    """平方欧氏成本去偏 Sinkhorn。x[N,d]、y[M,d]，wx、wy 各自和为 1。

    epsilon 的单位为潜坐标平方。固定迭代数给出近似对偶值，位置和正质量可微。
    """
    if not isfinite(epsilon) or epsilon <= 0 or iterations < 1:
        raise ValueError("Sinkhorn 需要正的有限 epsilon 和至少一次迭代")
    cross_cost = _squared_distance(x, y)
    # 有限迭代时平均两个方向，保持换序对称。
    cross = (_entropic_cost(cross_cost, wx, wy, epsilon, iterations, normalize_by_dim)
             + _entropic_cost(cross_cost.T, wy, wx, epsilon, iterations, normalize_by_dim)) / 2
    self_x = _entropic_cost(_squared_distance(x, x), wx, wx, epsilon, iterations, normalize_by_dim)
    self_y = _entropic_cost(_squared_distance(y, y), wy, wy, epsilon, iterations, normalize_by_dim)
    divergence = cross - (self_x + self_y) / 2
    return divergence / x.shape[1] if normalize_by_dim else divergence


def _rbf(x: Tensor, y: Tensor, scales: tuple[float, ...]) -> Tensor:
    distance = _squared_distance(x, y)
    return sum((-distance / (2 * scale**2)).exp() for scale in scales) / len(scales)


def _weighted_mmd(x, wx, y, wy, kernel) -> Tensor:
    return wx @ kernel(x, x) @ wx - 2 * (wx @ kernel(x, y) @ wy) + wy @ kernel(y, y) @ wy


def feature_mmd_squared(x: Tensor, wx: Tensor, y: Tensor, wy: Tensor, scales: tuple[float, ...]) -> Tensor:
    """多尺度 RBF MMD²（含对角项）。两侧的权重各自和为 1。"""
    return _weighted_mmd(x, wx, y, wy, lambda a, b: _rbf(a, b, scales))


def joint_mmd_squared(
    x: Tensor, wx: Tensor, qx: Tensor, y: Tensor, wy: Tensor, qy: Tensor,
    scales: tuple[float, ...], *, type_strength: float = 1.0,
) -> Tensor:
    """联合 V 统计量。qx[N,K]、qy[M,K] 的列同序，逐行是软类型概率或 one-hot。

    核的类型部分用类型相同的概率。Autograd 保留位置、概率和质量梯度。
    """
    def kernel(a, b):
        za, qa = a
        zb, qb = b
        return (1 + _rbf(za, zb, scales)) * (1 + type_strength * (qa @ qb.T))

    return _weighted_mmd((x, qx), wx, (y, qy), wy, kernel)


def _positive_divisor(mass: Tensor) -> Tensor:
    return torch.where(mass > 0, mass, 1)


def conditional_reliability(target_weights: Tensor, min_ess: int) -> Tensor:
    """观测逐类权重 [N,K] 的 ESS / min_ess，上限为 1，空类为 0。"""
    mass = target_weights.sum(0)
    normalized = target_weights / _positive_divisor(mass)
    return (min_ess * normalized.square().sum(0)).clamp_min(1).reciprocal() * (mass > 0)


def conditional_mmd_squared(x, wx, qx, y, wy, qy, scales, *, min_ess: int) -> Tensor:
    """对各类型内归一的 RBF MMD² 加权求平均。缺少观测的类型权重为零。"""
    weights_y = wy[:, None] * qy
    reliability = conditional_reliability(weights_y, min_ess)
    weights_x = wx[:, None] * qx
    weights_x = weights_x / _positive_divisor(weights_x.sum(0))
    weights_y = weights_y / _positive_divisor(weights_y.sum(0))
    xx = (weights_x * (_rbf(x, x, scales) @ weights_x)).sum(0)
    yy = (weights_y * (_rbf(y, y, scales) @ weights_y)).sum(0)
    xy = (weights_x * (_rbf(x, y, scales) @ weights_y)).sum(0)
    return (reliability * (xx + yy - 2 * xy)).mean()


def conditional_feature_mmd_squared(predicted, predicted_mass, target, target_mass, reliability) -> Tensor:
    """用联合随机特征的一阶矩计算条件 MMD²，保留类型归一化的梯度。"""
    pred_mean = predicted.reshape(len(predicted_mass), -1) / _positive_divisor(predicted_mass)[:, None]
    target_mean = target.reshape(len(target_mass), -1) / _positive_divisor(target_mass)[:, None]
    per_type = (pred_mean - target_mean).square().sum(1)
    return (reliability * per_type).mean()


def region_discrepancies(
    x: Tensor, wx: Tensor, qx: Tensor, gates_x: Tensor,
    y: Tensor, wy: Tensor, qy: Tensor, gates_y: Tensor,
    scales: tuple[float, ...],
) -> tuple[Tensor, Tensor]:
    """REGION-01。用 [N,J]、[M,J] 门函数返回逐区联合 MMD² 和软质量差。"""
    w_x, w_y = wx[:, None] * gates_x, wy[:, None] * gates_y
    k_xx = (1 + _rbf(x, x, scales)) * (1 + qx @ qx.T)
    k_xy = (1 + _rbf(x, y, scales)) * (1 + qx @ qy.T)
    k_yy = (1 + _rbf(y, y, scales)) * (1 + qy @ qy.T)
    # 门函数进入质量。各区域保留其原有尺度，包含组成及形状误差。
    mmd = (w_x * (k_xx @ w_x)).sum(0) + (w_y * (k_yy @ w_y)).sum(0) - 2 * (w_x * (k_xy @ w_y)).sum(0)
    return mmd, w_x.sum(0) - w_y.sum(0)
