"""将配置名映射到与训练、加载共用的漂移构造器。"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from torch import Tensor

from .affine import AffineMotion
from .base import TypedMotion
from .bounded_local import LocalMotion
from .extrapolation import LocalOT, Translation
from .gmr_affine import GMRAffine, GMRDissipative
from .leaky_sigmoid_field import LeakySigmoidField
from .mlp import Motion
from .type_dissipative import TypeDissipative
from .moving_center import MovingTypeDissipative
from .unbalanced_ot import PrototypeUOT

if TYPE_CHECKING:
    from ..train import FitConfig


Geometry = tuple[Tensor, Tensor, Tensor]


def _initialize_affine(model, z, mass, displacement):
    if displacement is not None:
        model.affine.bias.copy_(displacement)


def _initialize_local(model, z, mass, displacement):
    if displacement is not None:
        normalized = displacement / model.speed_limit
        normalized = normalized * (0.95 / normalized.norm().clamp_min(0.95))
        model.raw_velocity.copy_(normalized * (1 - normalized.square().sum()).rsqrt())


@dataclass(frozen=True)
class DriftSpec:
    build: Callable[[int, int, 'FitConfig', Geometry | int | None], TypedMotion]
    uses_anchors: bool = False
    initialize: Callable[[TypedMotion, Tensor, Tensor, Tensor | None], None] = _initialize_affine


DRIFT_REGISTRY = {
    'affine': DriftSpec(lambda d, k, cfg, _: AffineMotion(d, k, cfg.hidden_dim)),
    'mlp': DriftSpec(lambda d, k, cfg, _: Motion(d, k, cfg.hidden_dim, cfg.mlp_activation)),
    'bounded_local': DriftSpec(lambda d, k, cfg, geometry: LocalMotion(*geometry, k, cfg.hidden_dim),
                               uses_anchors=True, initialize=_initialize_local),
    'gmr_affine': DriftSpec(lambda d, k, cfg, _: GMRAffine(d, k, cfg.hidden_dim), initialize=GMRAffine.initialize),
    'gmr_dissipative': DriftSpec(lambda d, k, cfg, _: GMRDissipative(d, k, cfg.hidden_dim, cfg.gmr_kappa),
                                 initialize=GMRDissipative.initialize),
    'leaky_sigmoid_field': DriftSpec(lambda d, k, cfg, _: LeakySigmoidField(d, k, cfg.hidden_dim),
                                     initialize=LeakySigmoidField.initialize),
    'translation': DriftSpec(lambda d, k, cfg, _: Translation(d, k, cfg.hidden_dim)),
    'local_ot': DriftSpec(lambda d, k, cfg, rows: LocalOT(d, k, cfg.hidden_dim, rows or 0)),
    'type_dissipative': DriftSpec(lambda d, k, cfg, _: (
        MovingTypeDissipative if cfg.dissipative_center_mode == 'moving' else TypeDissipative)(
        d, k, cfg.hidden_dim, cfg.dissipative_kappa, cfg.dissipative_residual,
        freeze_dissipative_factor=cfg.freeze_dissipative_factor,
        proxy_mode=cfg.proxy_mode, prototype_count=cfg.prototype_count, uot_epsilon=cfg.uot_epsilon,
        uot_tau=cfg.uot_tau, uot_init_seed=cfg.uot_init_seed, uot_eta_new=cfg.uot_eta_new)),
    'prototype_uot': DriftSpec(lambda d, k, cfg, sizes: PrototypeUOT(d,k,cfg.hidden_dim,cfg,sizes)),
}


def drift_spec(name: str) -> DriftSpec:
    """解析注册名，兼容旧配置与 checkpoint 中的 local。"""
    if name == 'local':
        name = 'bounded_local'
    try:
        return DRIFT_REGISTRY[name]
    except KeyError:
        raise ValueError(f'未知漂移 {name!r}，可选 {", ".join(DRIFT_REGISTRY)}') from None
