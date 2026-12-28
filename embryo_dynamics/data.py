"""从快照经验测度抽样，并保留类型分层前的相对质量。"""

import torch
from torch import Tensor


def type_masses(labels: Tensor, weight: Tensor, type_count: int) -> Tensor:
    """对已归一化的 [N] 质量按 [N] 标签求和，返回按字典排序的 [K] 质量。"""
    return weight.new_zeros(type_count).scatter_add(0, labels, weight)


class StratifiedSampler:
    """在互斥正质量层内有放回抽样，每次抽取携带 p_h/n_h。"""

    def __init__(self, labels: Tensor, weight: Tensor, type_count: int, batch_size: int,
                 *, alpha: float | None = None) -> None:
        mass = type_masses(labels, weight, type_count)
        types = (mass > 0).nonzero(as_tuple=True)[0]
        if batch_size < len(types):
            raise ValueError('类型均衡抽样的 batch_size 必须覆盖所有正质量类型')
        if alpha is None:
            per_type, remainder = divmod(batch_size, len(types))
            counts = [per_type + int(i < remainder) for i in range(len(types))]
        else:
            if not 0 <= alpha <= 1:
                raise ValueError('尾部采样混合强度须在 [0,1] 内')
            # 最后一层为尾部。先保证每层一粒，再按配额缺口补足整数预算。
            quota = batch_size * (1 - alpha) * mass[types]
            quota[-1] += batch_size * alpha
            counts = quota.floor().clamp_min(1).long()
            while int(counts.sum()) < batch_size:
                counts[(quota - counts).argmax()] += 1
            while int(counts.sum()) > batch_size:
                excess = (counts - quota).masked_fill(counts <= 1, -torch.inf)
                counts[excess.argmax()] -= 1
            counts = counts.tolist()
        self.groups = []
        weights = []
        for k, count in zip(types, counts):
            rows = ((labels == k) & (weight > 0)).nonzero(as_tuple=True)[0]
            self.groups.append((rows, weight[rows], count))
            # 类型内按原行质量抽取，给每次抽取该类总质量的 1/count。
            weights.append((mass[k] / count).expand(count))
        self.weight = torch.cat(weights)
        if alpha is not None and float(self.weight.square().sum().reciprocal()) < 0.7 * batch_size:
            raise ValueError('分层源/目标 ESS 低于批量的 70%，请减少 alpha 或增加批量')

    def draw(self, generator: torch.Generator) -> Tensor:
        """返回 [batch_size] 有放回抽取的行索引，与 self.weight 按行对应。"""
        return torch.cat([
            rows[torch.multinomial(weight, count, replacement=True, generator=generator)]
            for rows, weight, count in self.groups
        ])
