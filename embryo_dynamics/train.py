"""从两个非配对快照拟合运动和可选的相对增长。见 docs/model.md。"""

from dataclasses import asdict, dataclass
from functools import partial
from math import isfinite
from pathlib import Path

import torch
from torch import Tensor
import torch.nn.functional as F

from . import __version__
from .contracts import ParticleState, Snapshot
from .data import StratifiedSampler, type_masses
from .drift.extrapolation import EndpointMotion
from .drift.affine import AffineMotion
from .drift.mlp import ACTIVATIONS
from .drift.registry import drift_spec
from .geometry import anchor_geometry, tail_geometry
from .growth.registry import BoundedGrowth
from .losses import conditional_mmd_squared, joint_mmd_squared, region_discrepancies, sinkhorn_divergence
from .models import RelativeGrowth, TypedMotion
from .solver import simulate

CHECKPOINT_FORMAT = 6


@dataclass(frozen=True)
class FitConfig:
    """diffusion 单位为工作坐标平方/发育日。growth_rate_bound 为零时关闭增长。"""

    seed: int = 17
    hidden_dim: int = 16
    batch_size: int = 64
    readout_steps: int = 180
    warmup_steps: int = 120
    joint_steps: int = 100
    learning_rate: float = 0.003
    readout_learning_rate: float = 0.01
    max_step: float = 0.125
    diffusion: float = 0.0
    sinkhorn_epsilon: float = 0.16
    sinkhorn_iterations: int = 16
    joint_strength: float = 0.3
    weight_decay: float = 0.01
    growth_rate_bound: float = 0.0
    growth_learning_rate: float = 0.01
    growth_shrinkage: float = 0.05
    balance_types: bool = False
    tail_sampling_alpha: float = 0.0
    region_strength: float = 0.0
    drift: str = 'mlp'
    anchor_count: int = 32
    bandwidth_multiple: float = 2.0
    speed_multiple: float = 2.0
    anchor_smoothness: float = 0.0
    initialize_mean_displacement: bool = False
    mlp_activation: str = 'silu'
    gmr_kappa: float = 0.1
    shape_strength: float = 0.0
    shape_min_ess: int = 16
    freeze_gmr_velocity: bool = False
    latent_scale_mode: str = 'none'
    kernel_scale_mode: str = 'rms'
    normalize_sinkhorn_by_dim: bool = False

    dissipative_kappa: float = .05
    proxy_strength: float = .1
    dissipative_residual: bool = False
    source_type_first_day: bool = False
    expr_mean_loss_weight: float = 0.
    prototype_count: int = 512
    uot_epsilon: float = 6.
    uot_tau: float = 5.
    uot_bandwidth: float = 1.
    uot_growth: bool = False
    uot_alpha: float = .75
    proxy_mode: str = 'nearest_shared'
    uot_init_seed: int = 17
    uot_eta_new: float = .25
    lr_schedule: str = 'constant'
    train_with_source_type: bool = False
    freeze_dissipative_factor: bool = False
    uot_within_type_kernel: bool = False
    dissipative_center_mode: str = 'pooled'

    def __post_init__(self) -> None:
        if self.dissipative_center_mode not in ('pooled', 'moving'):
            raise ValueError('Unknown dissipative center mode')
        if self.dissipative_center_mode == 'moving' and self.drift != 'type_dissipative':
            raise ValueError('Moving centers require type_dissipative drift')
        if type(self.uot_within_type_kernel) is not bool or (
                self.uot_within_type_kernel and self.drift != 'prototype_uot'):
            raise ValueError('uot_within_type_kernel must be boolean and requires prototype_uot when enabled')
        if type(self.freeze_dissipative_factor) is not bool:
            raise ValueError('freeze_dissipative_factor must be boolean')
        if self.freeze_dissipative_factor and self.drift != 'type_dissipative':
            raise ValueError('freeze_dissipative_factor requires type_dissipative')
        if type(self.train_with_source_type) is not bool or (self.train_with_source_type and
                (self.drift != 'type_dissipative' or not self.source_type_first_day)):
            raise ValueError('Training with source labels requires type_dissipative and source_type_first_day')
        if self.proxy_mode not in ('nearest_shared', 'uot_progenitor'):
            raise ValueError('Unknown type proxy mode')
        if self.proxy_mode == 'uot_progenitor' and (self.drift != 'type_dissipative' or self.latent_scale_mode != 'isotropic'):
            raise ValueError('UOT progenitors require isotropic type_dissipative motion')
        if type(self.uot_init_seed) is not int or self.uot_init_seed < 1 or not 0 < self.uot_eta_new <= 1:
            raise ValueError('Invalid UOT initialization seed or new-type displacement scale')
        if self.lr_schedule not in ('constant', 'cosine'):
            raise ValueError('Unknown learning rate schedule')
        if (not isfinite(self.dissipative_kappa) or self.dissipative_kappa <= 0
                or any(not isfinite(v) or v < 0 for v in (self.proxy_strength, self.expr_mean_loss_weight))
                or type(self.prototype_count) is not int or self.prototype_count < 1
                or any(not isfinite(v) or v <= 0 for v in (self.uot_epsilon, self.uot_tau, self.uot_bandwidth))
                or not 0 < self.uot_alpha <= 1):
            raise ValueError('Invalid stage-3 drift configuration')
        if self.expr_mean_loss_weight and self.drift != 'type_dissipative':
            raise ValueError('Auxiliary expression supervision requires type_dissipative')
        if self.source_type_first_day and self.drift != 'type_dissipative':
            raise ValueError('Source-type ablation requires type_dissipative')
        if self.drift == 'prototype_uot' and (self.growth_rate_bound or self.diffusion):
            raise ValueError('Prototype UOT uses closed-form growth and deterministic transport')
        if self.latent_scale_mode not in ('none', 'zscore', 'isotropic'):
            raise ValueError('Unknown latent_scale_mode')
        if self.kernel_scale_mode not in ('rms', 'radius'):
            raise ValueError('Unknown kernel_scale_mode')
        if type(self.normalize_sinkhorn_by_dim) is not bool:
            raise ValueError('normalize_sinkhorn_by_dim must be boolean')
        for name in ('hidden_dim', 'batch_size', 'readout_steps', 'sinkhorn_iterations', 'anchor_count', 'shape_min_ess'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} 必须是正整数')
        for name in ('warmup_steps', 'joint_steps', 'seed'):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f'{name} 必须是非负整数')
        if self.seed >= 2**64 - 2 or self.warmup_steps + self.joint_steps == 0:
            raise ValueError('种子超出范围或缺少训练步数')
        for name in ('learning_rate', 'readout_learning_rate', 'growth_learning_rate', 'max_step',
                     'sinkhorn_epsilon', 'bandwidth_multiple', 'speed_multiple', 'gmr_kappa'):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f'{name} 必须为有限正数')
        for name in ('diffusion', 'joint_strength', 'weight_decay', 'growth_rate_bound', 'growth_shrinkage',
                     'region_strength', 'anchor_smoothness', 'shape_strength'):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f'{name} 必须为有限非负数')
        if self.growth_rate_bound > 0 and self.joint_steps == 0:
            raise ValueError('学习增长需要至少一个联合训练步')
        if type(self.balance_types) is not bool or type(self.initialize_mean_displacement) is not bool:
            raise ValueError('balance_types 和 initialize_mean_displacement 必须为布尔值')
        if not 0 <= self.tail_sampling_alpha <= 1 or (self.tail_sampling_alpha and self.balance_types):
            raise ValueError('尾部分层强度须在 [0,1]，且与类型均衡互斥')
        if type(self.freeze_gmr_velocity) is not bool or (self.freeze_gmr_velocity and self.drift != 'gmr_affine'):
            raise ValueError('freeze_gmr_velocity 仅适用于 gmr_affine，且必须是布尔值')
        spec = drift_spec(self.drift)
        if self.drift in ('translation', 'local_ot') and self.growth_rate_bound:
            raise ValueError('经验位移拟合使用零增长')
        if self.anchor_smoothness and not spec.uses_anchors:
            raise ValueError('锚点平滑仅用于 bounded_local')
        if self.mlp_activation not in ACTIVATIONS or (self.drift != 'mlp' and self.mlp_activation != 'silu'):
            raise ValueError('MLP 激活可选 silu 或 tanh')
        if self.region_strength > 0 and self.joint_steps == 0:
            raise ValueError('区域损失需要至少一个联合训练步')


@dataclass(frozen=True)
class FittedDynamics:
    """已拟合模型及重用预测时必须匹配的坐标与类型元数据。"""

    motion: TypedMotion
    config: FitConfig
    representation_id: str
    type_vocab: tuple[str, ...]
    kernel_scales: tuple[float, ...]
    history: dict[str, list[float]]
    growth: RelativeGrowth | BoundedGrowth | None = None
    latent_mean: Tensor | None = None
    latent_scale: Tensor | None = None

    def __post_init__(self):
        if self.config.latent_scale_mode == 'none':
            if self.latent_mean is not None or self.latent_scale is not None:
                raise ValueError('Unexpected transform for unscaled latents')
            return
        layer = self.motion.type_readout[0]
        for value in (self.latent_mean, self.latent_scale):
            if (not isinstance(value, Tensor) or value.shape != (layer.in_features,)
                    or value.dtype != layer.weight.dtype or value.device != layer.weight.device
                    or not value.isfinite().all()):
                raise ValueError('Invalid latent transform for checkpoint coordinates')
        if (self.latent_scale <= 0).any():
            raise ValueError('Latent scales must be positive')
        if self.config.latent_scale_mode == 'isotropic' and not (self.latent_scale == self.latent_scale[0]).all():
            raise ValueError('Isotropic scales must be equal')

    def to_work(self, z: Tensor) -> Tensor:
        return z if self.latent_mean is None else (z - self.latent_mean) / self.latent_scale

    def to_raw(self, u: Tensor) -> Tensor:
        return u if self.latent_mean is None else u * self.latent_scale + self.latent_mean

    def training_record(self):
        """Keep per-step history and summarize the final (at most 50) objective values."""
        tail = self.history.get('objective', [])[-50:]
        record = dict(self.history)
        if tail:
            n = len(tail)
            mean = sum(tail) / n
            center = (n - 1) / 2
            slope = (sum((i - center) * (v - mean) for i, v in enumerate(tail))
                     / sum((i - center)**2 for i in range(n))) if n > 1 else None
            record.update(objective_last50_count=n, objective_last50_mean=mean, objective_last50_slope=slope)
        return record

    def growth_rate(self, z: Tensor, *, labels=None, forward=False) -> Tensor:
        """在外部原始潜坐标上读取相对增长率。"""
        return self.working_growth_rate(self.to_work(z), labels=labels, forward=forward)

    def working_growth_rate(self, z: Tensor, type_probs: Tensor | None = None, *, labels=None, forward=False) -> Tensor:
        """在训练工作坐标从位置 [N,d] 读出增长率 [N]，单位 day⁻¹。"""
        if self.config.drift == 'prototype_uot' and self.config.uot_growth:
            return self.motion.fields(z, forward=forward, labels=labels)[1]
        if self.growth is None:
            return z.new_zeros(len(z))
        q = self.motion.type_probs(z) if type_probs is None else type_probs
        if isinstance(self.growth, BoundedGrowth):
            return self.growth(z, q)
        return self.growth(q)

    def check_snapshot(self, snapshot: Snapshot) -> None:
        input_layer = self.motion.type_readout[0]
        if snapshot.representation_id != self.representation_id or snapshot.type_vocab != self.type_vocab:
            raise ValueError('快照的潜坐标标识和类型列顺序必须与模型一致')
        if (snapshot.z.shape[1] != input_layer.in_features or snapshot.z.dtype != input_layer.weight.dtype
                or snapshot.z.device != input_layer.weight.device):
            raise ValueError('快照的潜维数、dtype 和 device 必须与模型一致')


def _new_motion(feature_dim: int, type_count: int, config: FitConfig, *, dtype, device,
                local_geometry=None, motion_factory=None) -> TypedMotion:
    # 初始化使用局部 CPU 随机状态，调用方的全局随机序列保持原样。
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        if motion_factory is not None:
            model = motion_factory(config.hidden_dim)
        else:
            model = drift_spec(config.drift).build(feature_dim, type_count, config, local_geometry)
    if config.drift == 'gmr_affine':
        model.freeze_velocity = config.freeze_gmr_velocity
    return model.to(dtype=dtype, device=device)


def _weighted_spread(z: Tensor, weight: Tensor, mode: str = 'rms') -> float:
    variance = weight @ (z - weight @ z).square()
    squared = variance.sum() if mode == 'radius' else variance.mean()
    return max(float(squared.sqrt()), 1e-6)


def _learn_readout(model: TypedMotion, z: Tensor, labels: Tensor, mass: Tensor, cfg: FitConfig, generator) -> list[float]:
    optimizer = torch.optim.Adam(model.type_readout.parameters(), lr=cfg.readout_learning_rate)
    history = []
    for _ in range(cfg.readout_steps):
        rows = torch.multinomial(mass, cfg.batch_size, replacement=True, generator=generator)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model.type_readout(z[rows]), labels[rows])
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    model.type_readout.zero_grad(set_to_none=True)
    model.type_readout.requires_grad_(False)
    return history


def _transport(state: ParticleState, y: Tensor, wy: Tensor, config: FitConfig) -> Tensor:
    return sinkhorn_divergence(state.z, state.weight, y, wy, epsilon=config.sinkhorn_epsilon,
                               iterations=config.sinkhorn_iterations, normalize_by_dim=config.normalize_sinkhorn_by_dim)


def fit(snapshots: tuple[Snapshot, Snapshot], config: FitConfig, *, on_checkpoint=None, expression_target=None) -> FittedDynamics:
    """用 E8.5/E9.5 非配对快照拟合类型和运动。t=0、1，以发育日计。

    从各自的经验质量独立抽样。类型均衡时，批内每个类型保留原来的总质量。
    预热固定增长为零，联合阶段可优化相对增长及运动，位置和质量均保留梯度。
    初始化、批次、扩散使用可复现随机流。支持 CPU float32 和 float64。
    可选 on_checkpoint(step, fitted) 在任一步训练前后记录模型，step=0 表示已拟合类型读出。
    """
    if config.drift in ('translation', 'local_ot', 'prototype_uot'):
        fitted = initialize_dynamics(snapshots, config)
        if on_checkpoint is not None:
            on_checkpoint(0, fitted)
        return fitted
    return _fit(snapshots, config, on_checkpoint=on_checkpoint, expression_target=expression_target)


def _training_data(snapshots, scale_mode):
    source, target = snapshots
    if (source.time, target.time) != (0, 1):
        raise ValueError('训练协议需要 t=0 和 t=1 快照')
    if source.representation_id != target.representation_id or source.type_vocab != target.type_vocab:
        raise ValueError('训练快照须共用潜坐标标识和有序类型字典')
    if (source.z.shape[1] != target.z.shape[1] or source.z.dtype != target.z.dtype
            or source.z.device.type != 'cpu' or target.z.device.type != 'cpu'):
        raise ValueError('训练快照须有同一潜维数和 dtype，且位于 CPU')

    x, y = source.z.detach(), target.z.detach()
    wx = ParticleState.from_snapshot(source).weight.detach()
    wy = ParticleState.from_snapshot(target).weight.detach()
    z = torch.cat((x, y))
    labels = torch.cat((source.cell_type, target.cell_type))
    mass = torch.cat((wx, wy)) * 0.5
    mean = scale = None
    if scale_mode != 'none':
        mean = mass @ z
        variance = mass @ (z - mean).square()
        if scale_mode == 'isotropic':
            variance = variance.mean().expand_as(mean)
        scale = variance.sqrt().clamp_min(1e-6)
        z = (z - mean) / scale
        x, y = z.split((len(x), len(y)))
    return x, y, wx, wy, z, labels, mass, mean, scale


def _initialize_motion(config, x, y, wx, wy, z, mass, type_count, motion_factory=None, *, labels, raw_scale):
    spread = _weighted_spread(z, mass, config.kernel_scale_mode)
    scales = (0.5 * spread, spread, 2 * spread)
    local = None
    if drift_spec(config.drift).uses_anchors:
        local = anchor_geometry(z, mass, config.anchor_count, config.bandwidth_multiple, config.speed_multiple)
    model = _new_motion(x.shape[1], type_count, config, dtype=x.dtype, device=x.device,
                        local_geometry=local, motion_factory=motion_factory)
    if config.drift in ('type_dissipative', 'prototype_uot'):
        kx, ky = labels.split((len(x), len(y)))
        model.fit_types(x, y, wx, wy, kx, ky, raw_scale)
    elif isinstance(model, EndpointMotion):
        with torch.no_grad():
            model.fit_endpoints(x, wx, y, wy, config)
    elif motion_factory is None:
        displacement = wy @ y - wx @ x if config.initialize_mean_displacement else None
        with torch.no_grad():
            drift_spec(config.drift).initialize(model, z, mass, displacement)
    return model, scales


def initialize_dynamics(snapshots: tuple[Snapshot, Snapshot], config: FitConfig, *,
                        type_readout=None) -> FittedDynamics:
    """构造未拟合的漂移。类型读出可训练一次并在漂移家族之间复制。"""
    if config.growth_rate_bound:
        raise ValueError('初始化联合模型时，按增长家族单独创建增长场')
    x, y, wx, wy, z, labels, mass, mean, scale = _training_data(snapshots, config.latent_scale_mode)
    source, _ = snapshots
    model, scales = _initialize_motion(config, x, y, wx, wy, z, mass, len(source.type_vocab), labels=labels, raw_scale=scale)
    if type_readout is None:
        batches = torch.Generator().manual_seed(config.seed + 1)
        readout = _learn_readout(model, z, labels, mass, config, batches)
    else:
        model.type_readout.load_state_dict(type_readout.state_dict(), strict=True)
        readout = []
    return FittedDynamics(model.eval().requires_grad_(False), config, source.representation_id,
                          source.type_vocab, scales, {'readout_ce': readout}, latent_mean=mean, latent_scale=scale)


def _fit(snapshots, config, *, on_checkpoint=None, motion_factory=None, expression_target=None) -> FittedDynamics:
    source, target = snapshots
    x, y, wx, wy, z, labels, mass, mean, scale = _training_data(snapshots, config.latent_scale_mode)
    type_count = len(source.type_vocab)
    model, scales = _initialize_motion(config, x, y, wx, wy, z, mass, type_count, motion_factory, labels=labels, raw_scale=scale)
    growth = None
    if config.growth_rate_bound > 0:
        growth = RelativeGrowth(config.growth_rate_bound, type_masses(source.cell_type, wx, type_count))
    batches = torch.Generator().manual_seed(config.seed + 1)
    noise = torch.Generator().manual_seed(config.seed + 2)

    tail = tail_geometry(z, mass) if config.tail_sampling_alpha or config.region_strength else None
    if config.region_strength and not tail.region_counts:
        raise ValueError('训练尾部需要至少八个正质量观测才能拟合区域损失')
    source_sampler = target_sampler = None
    if config.balance_types:
        source_sampler = StratifiedSampler(source.cell_type, wx, type_count, config.batch_size)
        target_sampler = StratifiedSampler(target.cell_type, wy, type_count, config.batch_size)
    elif config.tail_sampling_alpha:
        source_sampler = StratifiedSampler(tail.layers(x), wx, 2, config.batch_size, alpha=config.tail_sampling_alpha)
        target_sampler = StratifiedSampler(tail.layers(y), wy, 2, config.batch_size, alpha=config.tail_sampling_alpha)
    if source_sampler is not None:
        weight_x, weight_y = source_sampler.weight, target_sampler.weight
    else:
        weight_x = weight_y = x.new_full((config.batch_size,), 1 / config.batch_size)

    readout = _learn_readout(model, z, labels, mass, config, batches)
    use_ridge = isinstance(model, AffineMotion)
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=config.learning_rate, weight_decay=0.0 if use_ridge else config.weight_decay,
    )
    if growth is not None:
        optimizer.add_param_group(dict(params=growth.parameters(), lr=config.growth_learning_rate, weight_decay=0.0))
    total_steps = config.warmup_steps + config.joint_steps
    scheduler = None
    if config.lr_schedule == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=0.1 * config.learning_rate)
    log_weight = weight_x.log()
    target_type = F.one_hot(target.cell_type, num_classes=type_count).to(y.dtype)
    source_type = F.one_hot(source.cell_type, type_count).to(x) if config.train_with_source_type else None
    moving = config.dissipative_center_mode == 'moving'
    origin = model.source_centers(x, wx, source.cell_type, training=True) if moving else None
    history = dict(readout_ce=readout, sinkhorn=[], joint_mmd_squared=[], objective=[])
    if config.expr_mean_loss_weight:
        history['expr_mean_loss'] = []
    if config.region_strength:
        history['region_loss'] = []
        target_windows = tail.windows(y)
    if config.shape_strength:
        history['conditional_mmd_squared'] = []
    if config.anchor_smoothness:
        distances = torch.cdist(model.anchors, model.anchors)
        distances.fill_diagonal_(torch.inf)
        neighbors = distances.argsort(dim=1)[:, :min(3, len(distances) - 1)]
        history['anchor_smoothness'] = []
    if growth is not None:
        history['growth_shrinkage'] = []
    fitted = FittedDynamics(model, config, source.representation_id, source.type_vocab, scales, history, growth, mean, scale)
    if on_checkpoint is not None:
        on_checkpoint(0, fitted)
    if config.expr_mean_loss_weight and expression_target is None:
        raise ValueError('Enabled expression loss requires a train-only observed expression target')
    for step in range(total_steps):
        if source_sampler is not None:
            rows_x, rows_y = source_sampler.draw(batches), target_sampler.draw(batches)
        else:
            rows_x = torch.multinomial(wx, config.batch_size, replacement=True, generator=batches)
            rows_y = torch.multinomial(wy, config.batch_size, replacement=True, generator=batches)
        joint_stage = step >= config.warmup_steps
        growth_field = fitted.working_growth_rate if joint_stage and growth is not None else None
        drift_field = model
        q0 = None
        if source_type is not None:
            q0 = source_type[rows_x]
            drift_field = partial(model, q=q0)
            if growth_field is not None:
                growth_field = partial(growth_field, type_probs=q0)
        if moving:
            drift_field = model.moving_field(origin, q0)
        state = simulate(ParticleState(x[rows_x], log_weight, source.time), [target.time], drift_field,
                         drift_with_time=moving, growth_rate=growth_field, max_step=config.max_step,
                         diffusion=config.diffusion, generator=noise)[target.time]
        positions, weights = state.z, state.weight
        target_z = y[rows_y]
        sinkhorn = _transport(state, target_z, weight_y, config)
        loss = sinkhorn
        if config.drift == 'type_dissipative':
            loss = loss + config.proxy_strength * model.proxy_penalty()
        if config.expr_mean_loss_weight:
            expr_loss = expression_target(
                fitted.to_raw(x[rows_x]), fitted.to_raw(positions), weight_x, weights, step)
            loss = loss + config.expr_mean_loss_weight * expr_loss
            history['expr_mean_loss'].append(float(expr_loss.detach()))
        if use_ridge and config.weight_decay:
            loss = loss + 0.5 * config.weight_decay * model.affine.weight.square().sum()
        if config.shape_strength or (joint_stage and (config.joint_strength or config.region_strength)):
            pred_type = model.type_probs(positions)
        if config.shape_strength:
            shape = conditional_mmd_squared(
                positions, weights, pred_type, target_z, weight_y, target_type[rows_y], scales,
                min_ess=config.shape_min_ess,
            )
            loss = loss + config.shape_strength * shape
            history['conditional_mmd_squared'].append(float(shape.detach()))
        if joint_stage and config.joint_strength > 0:
            joint = joint_mmd_squared(positions, weights, pred_type, target_z,
                                      weight_y, target_type[rows_y], scales)
            loss = loss + config.joint_strength * joint
            history['joint_mmd_squared'].append(float(joint.detach()))
        if joint_stage and config.region_strength:
            discrepancies, mass_delta = region_discrepancies(
                positions, weights, pred_type, tail.windows(positions),
                target_z, weight_y, target_type[rows_y], target_windows[rows_y], scales,
            )
            region_loss = (discrepancies + mass_delta.square()).sum()
            loss = loss + config.region_strength * region_loss
            history['region_loss'].append(float(region_loss.detach()))
        if config.anchor_smoothness and neighbors.numel():
            velocity = model.anchor_velocity()
            penalty = (velocity[:, None] - velocity[neighbors]).square().sum(2).mean()
            loss = loss + config.anchor_smoothness * penalty
            history['anchor_smoothness'].append(float(penalty.detach()))
        if growth_field is not None:
            rates = growth.type_rates()
            shrinkage = rates.square().mean()
            loss = loss + config.growth_shrinkage * shrinkage
            history['growth_shrinkage'].append(float(shrinkage.detach()))
        if not torch.isfinite(loss):
            raise FloatingPointError(f'运动损失在第 {step + 1} 步失去有限性')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        history['sinkhorn'].append(float(sinkhorn.detach()))
        history['objective'].append(float(loss.detach()))
        if on_checkpoint is not None:
            on_checkpoint(step + 1, fitted)
    model.eval().requires_grad_(False)
    if growth is not None:
        growth.eval().requires_grad_(False)
    return fitted


def save_checkpoint(fitted: FittedDynamics, path: Path) -> None:
    """保存推理所需的张量、配置和输入兼容性信息到新文件。"""
    if fitted.config.drift == 'prototype_uot' and fitted.motion.cfg != fitted.config:
        raise ValueError('Prototype motion and checkpoint configuration differ')
    path = Path(path)
    growth = fitted.growth
    ansatz = growth.name if isinstance(growth, BoundedGrowth) else 'legacy'
    cap = growth.cap if isinstance(growth, BoundedGrowth) else None
    with path.open('xb') as dest:
        torch.save(dict(format=CHECKPOINT_FORMAT, software_version=__version__,
                        state=fitted.motion.state_dict(), config=asdict(fitted.config),
                        latent_mean=fitted.latent_mean, latent_scale=fitted.latent_scale,
                        growth_ansatz=ansatz, growth_cap=cap,
                        growth=growth.state_dict() if growth is not None else None,
                        representation_id=fitted.representation_id, type_vocab=tuple(map(str, fitted.type_vocab)),
                        kernel_scales=fitted.kernel_scales, feature_dim=fitted.motion.type_readout[0].in_features,
                        train_times=(0.0, 1.0)), dest)


def load_checkpoint(path: Path) -> FittedDynamics:
    """从格式 1 至 6 的推理 checkpoint 在 CPU 重建冻结模型。"""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') not in (1, 2, 3, 4, 5, CHECKPOINT_FORMAT) or payload.get('train_times') != (0.0, 1.0):
        raise ValueError('不支持此 checkpoint 格式或训练时刻')
    config = FitConfig(**payload['config'])
    vocab = tuple(payload['type_vocab'])
    state = payload['state']
    local = None
    if drift_spec(config.drift).uses_anchors:
        local = tuple(state[key] for key in ('anchors', 'bandwidth', 'speed_limit'))
    elif config.drift == 'prototype_uot':
        local = (len(state['mass0']),len(state['mass1']))
    elif config.drift == 'local_ot':
        local = len(state['endpoints'])
    model = _new_motion(payload['feature_dim'], len(vocab), config,
                        dtype=state['type_readout.0.weight'].dtype, device='cpu', local_geometry=local)
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    growth_state = payload.get('growth')
    ansatz = payload['growth_ansatz'] if payload['format'] >= 5 else 'legacy'
    growth = None
    if ansatz == 'legacy':
        if (growth_state is not None) != (config.growth_rate_bound > 0):
            raise ValueError('checkpoint 增长参数与配置不一致')
        if growth_state is not None:
            growth = RelativeGrowth(config.growth_rate_bound, growth_state['reference_mass'])
    else:
        if growth_state is None:
            raise ValueError('checkpoint 缺少增长场状态')
        growth = BoundedGrowth(ansatz, payload['growth_cap'], growth_state['mean'],
                               growth_state['scale'], len(vocab))
    if isinstance(growth, BoundedGrowth):
        growth.mix_bounded_rates = config.drift == 'type_dissipative' and ansatz == 'type_constant'
    if growth is not None:
        growth.load_state_dict(growth_state, strict=True)
        growth.eval().requires_grad_(False)
    return FittedDynamics(model, config, payload['representation_id'], vocab, tuple(payload['kernel_scales']), {},
                          growth, payload.get('latent_mean') if payload['format'] >= 6 else None,
                          payload.get('latent_scale') if payload['format'] >= 6 else None)
