"""只依赖 t=0,1 位置与行质量的锚点、尾层和软区域。坐标保持原样。"""

from dataclasses import dataclass

import torch
from torch import Tensor


def weighted_quantile(values: Tensor, weight: Tensor, q: float) -> Tensor:
    ordered, rows = values.sort(stable=True)
    cdf = weight[rows].cumsum(0)
    return ordered[torch.searchsorted(cdf, q * cdf[-1])]


def anchor_geometry(z: Tensor, weight: Tensor, count: int, bandwidth_multiple: float,
                    speed_multiple: float) -> tuple[Tensor, Tensor, Tensor]:
    """DRIFT-01。由近质心的实测点起步，逐次选取离当前锚点集最远的实测点。"""
    center = weight @ z
    z = z[weight > 0]
    rows = [(z - center).square().sum(1).argmin()]
    nearest = (z - z[rows[0]]).square().sum(1)
    for _ in range(1, count):
        row = nearest.argmax()
        if nearest[row] <= 0:
            break
        rows.append(row)
        nearest = torch.minimum(nearest, (z - z[row]).square().sum(1))
    anchors = z[torch.stack(rows)]
    radius = weighted_quantile((z - center).norm(dim=1), weight[weight > 0], 0.9).clamp_min(1e-6)
    if len(anchors) == 1:
        scale = radius
    else:
        distances = torch.cdist(anchors, anchors, compute_mode='donot_use_mm_for_euclid_dist')
        distances.fill_diagonal_(torch.inf)
        scale = distances.min(dim=1).values.median().clamp_min(1e-6)
    return anchors, bandwidth_multiple * scale, speed_multiple * radius


@dataclass(frozen=True)
class TailGeometry:
    center: Tensor
    radius: Tensor
    region_centers: Tensor
    region_widths: Tensor
    region_counts: tuple[int, ...]

    def layers(self, z: Tensor) -> Tensor:
        return ((z - self.center).norm(dim=1) > self.radius).long()

    def windows(self, z: Tensor) -> Tensor:
        """REGION-01。返回 [N,J] 的固定 Gaussian 门，保留位置梯度。"""
        distance = (z[:, None, :] - self.region_centers).square().sum(2)
        return (-distance / (2 * self.region_widths.square())).exp()


def tail_geometry(z: Tensor, weight: Tensor) -> TailGeometry:
    """以训练合并质量的径向 90% 分位为界，沿尾部主轴最多建两个区域。"""
    center = weight @ z
    radii = (z - center).norm(dim=1)
    radius = weighted_quantile(radii, weight, 0.9)
    tail = (weight > 0) & (radii > radius)
    points, mass = z[tail], weight[tail]
    groups = ()
    if len(points) >= 8:
        tail_center = (mass / mass.sum()) @ points
        centered = points - tail_center
        covariance = centered.T @ (mass[:, None] * centered)
        axis = torch.linalg.eigh(covariance).eigenvectors[:, -1]
        axis = axis * axis[axis.abs().argmax()].sign()
        position = centered @ axis
        low = position <= weighted_quantile(position, mass, 0.5)
        groups = (low, ~low) if min(int(low.sum()), int((~low).sum())) >= 8 else (torch.ones_like(low),)
    centers, widths, counts = [], [], []
    for group in groups:
        w = mass[group] / mass[group].sum()
        pos = points[group]
        origin = w @ pos
        centers.append(origin)
        widths.append((w @ (pos - origin).square().sum(1)).sqrt().clamp_min(0.15 * radius).clamp_min(1e-6))
        counts.append(len(pos))
    return TailGeometry(center, radius, torch.stack(centers) if centers else z[:0],
                        torch.stack(widths) if widths else weight[:0], tuple(counts))
