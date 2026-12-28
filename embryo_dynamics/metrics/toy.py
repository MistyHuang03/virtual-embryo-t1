"""Evaluate the two physical toy coordinates as two features."""
import numpy as np
import torch

from .t1 import T1Scorer, aggregate


TOY_PROTOCOL = 'toy-t1-distribution-v1'
TOY_WEIGHTS = dict(mmd_u=0.6, variogram=0.4)


def equal_weight_positions(prediction, *, seed):
    """Keep uniform clouds intact and resample nonuniform masses at fixed size."""
    z, weight = prediction.z, prediction.weight
    if not torch.all(weight == weight[0]):
        rng = torch.Generator(device=z.device).manual_seed(seed)
        z = z[torch.multinomial(weight, len(z), replacement=True, generator=rng)]
    return z.detach().cpu().numpy()


class ToyT1Scorer:
    """The target's disjoint halves define scoring truth and sampling ceiling."""

    def __init__(self, target, reference, *, seed=0):
        if (target.z.shape[1] != 2 or reference.z.shape[1] != 2
                or len(target.z) < 4 or reference.time >= target.time
                or target.representation_id != reference.representation_id):
            raise ValueError('toy 评分需要同一二维坐标系、至少四个真值样本和较早的 reference')
        for snapshot in (target, reference):
            weight = snapshot.sample_weight
            if weight is not None and not torch.all(weight == weight[0]):
                raise ValueError('toy 真值和 reference 须为等权观测')
        self.target = target
        self.seed = seed
        ref = reference.z.detach().cpu().numpy()
        truth = target.z.detach().cpu().numpy()
        order = np.random.default_rng(seed).permutation(len(truth))
        half = len(truth) // 2
        self.scorer = T1Scorer(truth[order[:half]], ref, seed=seed)
        floor = self.scorer.raw(ref)
        ceiling = self.scorer.raw(truth[order[half:]])
        self.anchors = {key: (floor[key], ceiling[key]) for key in TOY_WEIGHTS}
        # Sampling can make copy_last beat a split-half ceiling. Such a metric
        # cannot be calibrated on that split, but its raw error is still reported.
        usable = {key: weight for key, weight in TOY_WEIGHTS.items()
                  if floor[key] is not None and ceiling[key] is not None and floor[key] - ceiling[key] >= 1e-12}
        total = sum(usable.values())
        self.weights = {key: weight / total for key, weight in usable.items()}

    def score(self, prediction):
        if (prediction.time != self.target.time or prediction.z.shape[1] != 2
                or prediction.representation_id != self.target.representation_id):
            raise ValueError('toy 预测与真值的时间或二维坐标不匹配')
        raw = self.scorer.raw(equal_weight_positions(prediction, seed=self.seed))
        calibrated = aggregate(raw, self.anchors, self.weights) if self.weights else dict(skill={}, score=None)
        return dict(protocol=TOY_PROTOCOL, seed=self.seed, truth_cells=len(self.scorer.target),
                    raw=raw, anchors=self.anchors, weights=self.weights, **calibrated)
