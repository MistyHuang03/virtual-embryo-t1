"""独立测量带权潜空间预测。输入和参考使用相同坐标、字典及时间。"""

import torch
from torch import Tensor

from .contracts import ParticleState, Prediction, Snapshot
from .losses import feature_mmd_squared, joint_mmd_squared
from .predict import fixed_type_prediction


def weighted_moments(prediction: Prediction) -> tuple[Tensor, Tensor]:
    """按全局归一化质量计算总体均值 [d] 和总体协方差 [d,d]。"""
    mean = prediction.weight @ prediction.z
    centered = prediction.z - mean
    cov = centered.T @ (prediction.weight[:, None] * centered)
    return mean, cov


def type_mass(prediction: Prediction) -> Tensor:
    """对逐行类型概率按质量求平均，得到按 type_vocab 排列的类型比例 [K]。"""
    return prediction.weight @ prediction.type_probs


def _projection_quantiles(z: Tensor, weight: Tensor, directions: Tensor) -> tuple[Tensor, Tensor]:
    values, order = (directions @ z.T).sort(dim=1)
    cdf = weight[order].cumsum(dim=1).clamp_max(1)
    cdf[:, -1] = 1
    return values, cdf


def projected_quantiles(z: Tensor, weight: Tensor, directions: Tensor, levels: tuple[float, ...]) -> Tensor:
    """按方向返回带权经验分位数 [方向, 分位]，要求 levels 均位于 (0,1)。"""
    values, cdf = _projection_quantiles(z, weight, directions)
    probabilities = values.new_tensor(levels).expand(len(directions), -1).contiguous()
    return values.gather(1, torch.searchsorted(cdf, probabilities))


def conditional_quantile_errors(prediction: Prediction, target: Snapshot, directions: Tensor) -> dict:
    """各类独立归一化后，在给定方向比较 10%、50%、90%、95% 分位数的 RMS。"""
    observed = fixed_type_prediction(ParticleState.from_snapshot(target), target)
    levels = (0.10, 0.50, 0.90, 0.95)
    errors = {}
    for index, label in enumerate(target.type_vocab):
        wx = prediction.weight * prediction.type_probs[:, index]
        wy = observed.weight * observed.type_probs[:, index]
        errors[label] = None
        if wx.sum() > 0 and wy.sum() > 0:
            x = projected_quantiles(prediction.z, wx / wx.sum(), directions, levels)
            y = projected_quantiles(observed.z, wy / wy.sum(), directions, levels)
            errors[label] = float((x - y).square().mean().sqrt())
    return errors


def sliced_wasserstein2(x: Tensor, wx: Tensor, y: Tensor, wy: Tensor, directions: Tensor) -> Tensor:
    """在固定单位方向上精确积分带权经验分位数差平方，再平均并取平方根。"""
    values_x, cdf_x = _projection_quantiles(x, wx, directions)
    values_y, cdf_y = _projection_quantiles(y, wy, directions)
    breakpoints = torch.cat((cdf_x.new_zeros((len(directions), 1)), cdf_x, cdf_y), dim=1).sort(dim=1).values
    widths = breakpoints.diff(dim=1)
    midpoints = (breakpoints[:, 1:] + breakpoints[:, :-1]).contiguous() / 2
    quantiles_x = values_x.gather(1, torch.searchsorted(cdf_x.contiguous(), midpoints))
    quantiles_y = values_y.gather(1, torch.searchsorted(cdf_y.contiguous(), midpoints))
    return (widths * (quantiles_x - quantiles_y).square()).sum(dim=1).mean().sqrt()


def compare_sliced(x, wx, qx, y, wy, qy, directions, type_vocab):
    """比较两个带权软类型点云，保留每个类型的质量和条件 SW₂。"""
    mx, my = wx @ qx, wy @ qy
    conditional = {}
    for index, label in enumerate(type_vocab):
        conditional[label] = None
        if mx[index] > 0 and my[index] > 0:
            conditional[label] = float(sliced_wasserstein2(
                x, wx * qx[:, index] / mx[index], y, wy * qy[:, index] / my[index], directions,
            ))
    return dict(sliced_w2=float(sliced_wasserstein2(x, wx, y, wy, directions)),
                type_tv=float((mx - my).abs().sum() / 2), type_mass=mx.tolist(), target_type_mass=my.tolist(),
                conditional_sliced_w2=conditional)


@torch.no_grad()
def score_sliced(prediction: Prediction, target: Snapshot, directions: Tensor) -> dict:
    """给同一时刻、同一潜坐标的带权点云计算全局与逐类 SW₂、类型 TV。"""
    if (prediction.time != target.time or prediction.representation_id != target.representation_id
            or prediction.type_vocab != target.type_vocab or prediction.z.shape[1] != target.z.shape[1]
            or prediction.z.dtype != target.z.dtype or prediction.z.device != target.z.device):
        raise ValueError('评价目标与预测的时间、潜坐标、dtype、device 或类型字典不一致')
    observed = fixed_type_prediction(ParticleState.from_snapshot(target), target)
    values = compare_sliced(prediction.z, prediction.weight, prediction.type_probs,
                            observed.z, observed.weight, observed.type_probs, directions, target.type_vocab)
    return {key: values[key] for key in ('sliced_w2', 'type_tv', 'conditional_sliced_w2')}


def score_forecast(
    prediction: Prediction, target: Snapshot, directions: Tensor, kernel_scales: tuple[float, ...],
) -> dict:
    """评估模拟给定时刻的独立目标快照。软类型用于组成和条件分布指标。"""
    if (prediction.representation_id != target.representation_id or prediction.type_vocab != target.type_vocab
            or prediction.time != target.time or prediction.z.shape[1] != target.z.shape[1]
            or prediction.z.device != target.z.device or prediction.z.dtype != target.z.dtype):
        raise ValueError('评价目标与预测的时间、潜坐标或类型字典不一致')
    observed = fixed_type_prediction(ParticleState.from_snapshot(target), target)
    x, wx, qx = prediction.z, prediction.weight, prediction.type_probs
    y, wy, qy = observed.z, observed.weight, observed.type_probs
    mx, my = type_mass(prediction), type_mass(observed)
    mean_x, cov_x = weighted_moments(prediction)
    mean_y, cov_y = weighted_moments(observed)
    conditional = {}
    for index, label in enumerate(target.type_vocab):
        if mx[index] > 0 and my[index] > 0:
            conditional[label] = float(feature_mmd_squared(x, wx * qx[:, index] / mx[index],
                                                           y, wy * qy[:, index] / my[index], kernel_scales))
        else:
            conditional[label] = None
    return dict(
        sliced_w2=float(sliced_wasserstein2(x, wx, y, wy, directions)),
        mmd_squared=float(feature_mmd_squared(x, wx, y, wy, kernel_scales)),
        joint_mmd_squared=float(joint_mmd_squared(x, wx, qx, y, wy, qy, kernel_scales)),
        type_tv=float((mx - my).abs().sum() / 2),
        type_mass=mx.tolist(), target_type_mass=my.tolist(), conditional_mmd_squared=conditional,
        max_mean_error=float((mean_x - mean_y).abs().max()), max_cov_error=float((cov_x - cov_y).abs().max()),
        **prediction.diagnostics,
    )
