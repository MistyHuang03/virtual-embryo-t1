"""从位置与固定训练锚点量化门控集中程度。中心有效数与粒子质量 ESS 分别计算。"""

import torch
from torch import Tensor

from .bounded_local import LocalMotion


@torch.no_grad()
def gate_diagnostics(model: LocalMotion, z: Tensor) -> dict[str, Tensor]:
    """由 [N,d] 返回每行的有效中心数、最大门控概率和最近中心距离 [N]。"""
    weights = model.gate_weights(z)
    distances = torch.cdist(z, model.anchors, compute_mode='donot_use_mm_for_euclid_dist')
    return {
        'effective_centers': weights.square().sum(dim=1).reciprocal(),
        'max_gate': weights.amax(dim=1),
        'nearest_distance': distances.amin(dim=1),
    }
