"""定义快照、内部粒子和带权预测。张量坐标和质量约定见 docs/model.md。"""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor


def _check_coordinates(z: Tensor) -> None:
    if z.ndim != 2 or min(z.shape) == 0 or z.dtype not in (torch.float32, torch.float64):
        raise ValueError("z 必须是非空的 [N, d] float32 或 float64 张量")
    if not torch.isfinite(z).all():
        raise ValueError("z 必须有限")


def _check_metadata(time: float, representation_id: str, type_vocab: tuple[str, ...]) -> None:
    if not isfinite(time) or not representation_id or not type_vocab:
        raise ValueError("必须提供有限时间、潜坐标标识和有序类型字典")
    if not all(isinstance(label, str) and label for label in type_vocab):
        raise ValueError("类型名称必须为非空字符串")
    if len(set(type_vocab)) != len(type_vocab):
        raise ValueError("类型字典中的名称必须唯一")


def _check_mass(values: Tensor, z: Tensor) -> None:
    if values.shape != (len(z),) or values.device != z.device or values.dtype != z.dtype:
        raise ValueError("质量必须为 [N]，且与 z 的 dtype 和 device 一致")


def _check_labels(labels: Tensor, z: Tensor, type_count: int) -> None:
    if labels.shape != (len(z),) or labels.dtype != torch.long or labels.device != z.device:
        raise ValueError("cell_type 必须是与 z 同设备的 [N] int64 张量")
    if (labels < 0).any() or (labels >= type_count).any():
        raise ValueError("cell_type 超出 type_vocab 的索引范围")


@dataclass(frozen=True)
class Snapshot:
    """实测或独立采样的非配对快照。time 以 E8.5 为原点，单位为发育日。

    z 为同一 representation_id 的 [N, d] 潜坐标。cell_type 为 [N] 整数索引。
    sample_weight 按行提供非负采样质量，为空时各行等质量。
    """

    z: Tensor
    cell_type: Tensor
    time: float
    representation_id: str
    type_vocab: tuple[str, ...]
    sample_weight: Tensor | None = None

    def __post_init__(self) -> None:
        _check_coordinates(self.z)
        _check_metadata(self.time, self.representation_id, self.type_vocab)
        _check_labels(self.cell_type, self.z, len(self.type_vocab))
        if self.sample_weight is not None:
            weight = self.sample_weight
            _check_mass(weight, self.z)
            if not torch.isfinite(weight).all() or (weight < 0).any() or not (weight > 0).any():
                raise ValueError("sample_weight 必须有限、非负且至少有一个正数")


@dataclass(frozen=True)
class ParticleState:
    """粒子状态 [N,d] 与相对对数质量 [N]。-inf 表示零质量。

    time 使用发育日。预留的 branch 为 [N] 整数状态，由求解器原样携带。
    """

    z: Tensor
    log_weight: Tensor
    time: float
    branch: Tensor | None = None

    def __post_init__(self) -> None:
        _check_coordinates(self.z)
        _check_mass(self.log_weight, self.z)
        if not isfinite(self.time):
            raise ValueError("time 必须有限")
        if (self.log_weight.isnan() | self.log_weight.isposinf()).any() or not self.log_weight.isfinite().any():
            raise ValueError("log_weight 允许 -inf，且至少一项必须有限")
        if self.branch is not None:
            if self.branch.shape != (len(self.z),) or self.branch.dtype != torch.long or self.branch.device != self.z.device:
                raise ValueError("branch 必须是与 z 同设备的 [N] int64 张量")

    @classmethod
    def from_snapshot(cls, snapshot: Snapshot) -> "ParticleState":
        """保留同一潜坐标中的各行与相对采样质量。"""
        if snapshot.sample_weight is None:
            log_weight = snapshot.z.new_zeros(len(snapshot.z))
        else:
            log_weight = snapshot.sample_weight.log()
        log_weight = log_weight - torch.logsumexp(log_weight, dim=0)
        return cls(snapshot.z, log_weight, snapshot.time)

    @property
    def weight(self) -> Tensor:
        """返回全局和为 1 的相对质量 [N]，保留质量梯度。"""
        return torch.softmax(self.log_weight, dim=0)


@dataclass(frozen=True)
class Prediction:
    """带权联合预测。weight 全体和为 1，type_probs 每行和为 1。

    z[N,d]、weight[N]、type_probs[N,K] 按行对应，列顺序为 type_vocab。
    z 保留 representation_id 所标识的潜坐标。time 以发育日计。
    """

    z: Tensor
    weight: Tensor
    type_probs: Tensor
    time: float
    representation_id: str
    type_vocab: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_coordinates(self.z)
        _check_metadata(self.time, self.representation_id, self.type_vocab)
        _check_mass(self.weight, self.z)
        probs = self.type_probs
        if probs.shape != (len(self.z), len(self.type_vocab)) or probs.dtype != self.z.dtype or probs.device != self.z.device:
            raise ValueError("type_probs 必须是与 z 同 dtype、同设备的 [N, K] 张量")
        if (self.weight < 0).any() or not torch.isclose(self.weight.sum(), self.weight.new_tensor(1)):
            raise ValueError("weight 必须非负且全局和为 1")
        if (probs < 0).any() or not torch.allclose(probs.sum(1), probs.new_ones(len(probs))):
            raise ValueError("type_probs 必须非负且每行和为 1")

    @property
    def diagnostics(self) -> dict[str, float]:
        """ESS、相对 ESS 和最大权重，用于记录和绘图。"""
        ess = float(self.weight.detach().square().sum().reciprocal())
        return {"ess": ess, "relative_ess": ess / len(self.z), "max_weight": float(self.weight.detach().max())}


@dataclass(frozen=True)
class SampleBatch:
    """从预测联合测度抽出的等权样本，保留坐标与类型字典。

    z[N,d] 和 cell_type[N] 按行对应，time 的单位是发育日。
    """

    z: Tensor
    cell_type: Tensor
    time: float
    representation_id: str
    type_vocab: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_coordinates(self.z)
        _check_metadata(self.time, self.representation_id, self.type_vocab)
        _check_labels(self.cell_type, self.z, len(self.type_vocab))
