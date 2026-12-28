"""将局部 OT 的一日经验位移投影到现有 GMR 的四个仿射专家。"""

from copy import deepcopy
from dataclasses import replace
from math import isfinite

import torch

from .extrapolation import LocalOT
from .gmr_affine import GMRAffine
from ..train import FittedDynamics


@torch.no_grad()
def calibrate_gmr_displacement(
    gmr: FittedDynamics, ot: FittedDynamics | None = None, *, strength: float = .5,
    ridge: float = .001, freeze_velocity: bool = True,
) -> FittedDynamics:
    """在同一训练集拟合的零增长 GMR 与 OT 上构造独立 checkpoint。

    在 OT 的 t=1 正质量观测上，按经验质量以岭回归逼近平滑位移与原 GMR
    的差。两帧间隔一日，位移以潜单位计，数值等于日平均速度。保持原门控、
    类型读出和扩散。strength=0 只切换推进规则，可省略 OT。输入模型不被修改。
    """
    if not isinstance(gmr.motion, GMRAffine):
        raise ValueError('需要已拟合的 gmr_affine 模型')
    if not (isfinite(ridge) and ridge > 0 and isfinite(strength) and 0 <= strength <= 1):
        raise ValueError('ridge 必须为有限正数，strength 须在 [0,1]')
    if gmr.growth is not None and getattr(gmr.growth, 'name', None) != 'zero_relative':
        raise ValueError('位移校准只接受零增长模型')
    if strength:
        if ot is None or not isinstance(ot.motion, LocalOT):
            raise ValueError('非零校准强度需要已拟合的 local_ot 模型')
        if ot.growth is not None and getattr(ot.growth, 'name', None) != 'zero_relative':
            raise ValueError('位移校准只接受零增长模型')
        if (gmr.representation_id != ot.representation_id or gmr.type_vocab != ot.type_vocab
                or gmr.motion.centers.shape[1] != ot.motion.endpoints.shape[1]
                or gmr.motion.centers.dtype != ot.motion.endpoints.dtype
                or gmr.motion.centers.device != ot.motion.endpoints.device):
            raise ValueError('GMR 与 OT 的坐标、类型、维数、精度和设备必须一致')
    config = replace(gmr.config, freeze_gmr_velocity=freeze_velocity)
    motion = deepcopy(gmr.motion).eval().requires_grad_(False)
    motion.freeze_velocity = freeze_velocity
    history = dict(gmr.history)
    if strength:
        endpoints = ot.motion.endpoints
        y = gmr.to_work(ot.to_raw(endpoints))
        w = ot.motion.log_mass.double().softmax(0)
        center = w @ y.double()
        centered = y.double() - center
        scale = (w @ centered.square().mean(1)).sqrt().clamp_min(1e-6)
        features = torch.cat((centered / scale, torch.ones_like(centered[:, :1])), dim=1)
        gates = motion.gate_weights(y).double()
        design = (gates[:, :, None] * features[:, None, :]).flatten(1)
        target = ot.motion(endpoints).double()
        if ot.latent_scale is not None:
            target = target * ot.latent_scale
        if gmr.latent_scale is not None:
            target = target / gmr.latent_scale
        residual = target - motion(y).double()
        weighted = design.T * w
        normal = weighted @ design
        normal.diagonal().add_(ridge)
        coefficients = torch.linalg.solve(normal, weighted @ residual).reshape(gates.shape[1], -1, y.shape[1])
        slope = coefficients[:, :-1].mT / scale
        intercept = coefficients[:, -1] - slope @ center
        motion.expert_matrix.add_((strength * slope).to(motion.expert_matrix))
        motion.expert_bias.add_((strength * intercept).to(motion.expert_bias))
        history['ot_displacement_rms'] = [
            float((w @ diff.square().sum(1)).sqrt()) for diff in (residual, target - motion(y).double())
        ]
    return replace(gmr, motion=motion, config=config, history=history)
