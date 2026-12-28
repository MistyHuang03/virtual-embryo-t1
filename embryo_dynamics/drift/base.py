"""自治漂移遵循求解器的 b(z) 接口，[N,d] → [N,d]，以潜单位/日计。"""

from torch import Tensor, nn


class TypedMotion(nn.Module):
    def __init__(self, feature_dim: int, type_count: int, hidden_dim: int) -> None:
        super().__init__()
        self.type_readout = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, type_count),
        )

    def type_probs(self, z: Tensor) -> Tensor:
        """TYPE-01。由位置 [N,d] 得到当前类型概率 [N,K]，按行归一化。"""
        # 冻结 readout 参数后仍需要 q 对 z 的导数，供漂移与联合损失反传。
        return self.type_readout(z).softmax(dim=-1)
