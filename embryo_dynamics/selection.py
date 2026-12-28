"""用实测 t=2 快照给已拟合的候选评分，全程不计算梯度。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from .contracts import Snapshot
from .evaluate import conditional_quantile_errors, score_sliced
from .predict import predict
from .train import FittedDynamics, load_checkpoint

if TYPE_CHECKING:
    from .metrics.toy import ToyT1Scorer


def _path_score(report: dict) -> float:
    conditional = [value for value in report['conditional_sliced_w2'].values() if value is not None]
    average = sum(conditional) / len(conditional) if conditional else 0.0
    score = report['sliced_w2'] + 0.5 * average + 0.5 * report['type_tv']
    quantiles = [value for value in report.get('conditional_quantile_rmse', {}).values() if value is not None]
    return score + 0.5 * (mean(quantiles) if quantiles else 0.0)


@torch.no_grad()
def validate_drift(
    fitted: FittedDynamics, observed_0: Snapshot, observed_1: Snapshot, validation_2: Snapshot,
    directions: Tensor, *, seed: int, primary: str = 'equal',
    quantile_directions: Tensor | None = None,
    toy_scorer: 'ToyT1Scorer | None' = None,
) -> dict:
    """等权合并实测 1→2 和连续 0→2。用固定投影 [P,d]，两条路径各有固定噪声流。

    若提供训练确定的 quantile_directions，评分追加 0.5 × 类型条件分位误差均值。
    启用 toy_scorer 后以 100 减 toy 校准分排名，保留潜空间诊断。
    score 越低越好。给所有候选传入相同快照、投影和种子。此函数只读模型和快照。
    """
    if (observed_0.time, observed_1.time, validation_2.time) != (0, 1, 2):
        raise ValueError('双路径选型仅接受 t=0、1、2 快照')
    if primary not in ('equal', 'restart'):
        raise ValueError('选型指标须为 equal 或 restart')
    fitted.check_snapshot(validation_2)
    restarted = predict(fitted, observed_1, (2,), seed=seed)[2]
    continuous = predict(fitted, observed_0, (1, 2), seed=seed + 1)[2]
    path_12 = score_sliced(restarted, validation_2, directions)
    path_02 = score_sliced(continuous, validation_2, directions)
    if quantile_directions is not None:
        path_12['conditional_quantile_rmse'] = conditional_quantile_errors(restarted, validation_2, quantile_directions)
        path_02['conditional_quantile_rmse'] = conditional_quantile_errors(continuous, validation_2, quantile_directions)
    score = _path_score(path_12)
    if primary == 'equal':
        score = 0.5 * (score + _path_score(path_02))
    if toy_scorer is not None:
        path_12['toy_t1'] = toy_scorer.score(restarted)
        path_02['toy_t1'] = toy_scorer.score(continuous)
        skills = [path_12['toy_t1']['score']]
        if primary == 'equal':
            skills.append(path_02['toy_t1']['score'])
        if None in skills:
            raise ValueError('toy t=2 缺少可校准的 MMD 和 CSS 锚点')
        score = 100 - mean(skills)
    return dict(score=score,
                path_12=path_12, path_02=path_02)


@dataclass(frozen=True)
class ValidationSplit:
    """一组配对用于比较候选的 t=0、1、2 快照、[P,d] 单位投影和预测种子。"""

    observed_0: Snapshot
    observed_1: Snapshot
    validation_2: Snapshot
    directions: Tensor
    seed: int
    quantile_directions: Tensor | None = None


@dataclass(frozen=True)
class RankedCandidate:
    name: str
    checkpoint_step: int
    score: float
    validation: tuple[dict, ...]

    @property
    def sort_key(self) -> tuple[float, int, str]:
        return self.score, self.checkpoint_step, self.name


@dataclass(frozen=True)
class DriftSelection:
    """ranking[0] 为首选。models 按验证组输入顺序给出首选的可预测实例。"""

    ranking: tuple[RankedCandidate, ...]
    models: tuple[FittedDynamics, ...]


def select_drift(
    candidates: Mapping[tuple[str, int], Sequence[FittedDynamics | Path]],
    splits: Sequence[ValidationSplit], *, max_step: float,
    primary: str = 'equal', toy_t1: bool = False,
) -> DriftSelection:
    """按 t=2 双路径分数的跨组均值选择已拟合模型。

    每个候选以 (配置名, checkpoint 步数) 为键，按 splits 的顺序提供模型或文件。
    所有候选共用推理步长及各组输入。分数相同时优先较早步数，再按配置名排序。
    返回的模型用选型时的 max_step 推理，原模型和 checkpoint 保持原状。
    """
    if not candidates or not splits:
        raise ValueError('至少需要一个候选和一组验证快照')
    if not isfinite(max_step) or max_step <= 0:
        raise ValueError('max_step 必须为有限正数')
    scorers = {}
    if toy_t1:
        from .metrics.toy import ToyT1Scorer
        scorers = {i: ToyT1Scorer(split.validation_2, split.observed_1) for i, split in enumerate(splits)}
    ranking = []
    best = None
    winning_models = ()
    for (name, step), sources in candidates.items():
        if not isinstance(name, str) or not name or type(step) is not int or step < 0:
            raise ValueError('候选键需要配置名和非负整数 checkpoint 步数')
        if len(sources) != len(splits):
            raise ValueError(f'{name} 第 {step} 步的模型数须与验证组数一致')

        models, reports = [], []
        for i, (source, split) in enumerate(zip(sources, splits)):
            fitted = load_checkpoint(source) if isinstance(source, Path) else source
            fitted = replace(fitted, config=replace(fitted.config, max_step=max_step))
            report = validate_drift(fitted, split.observed_0, split.observed_1, split.validation_2,
                                    split.directions, seed=split.seed, primary=primary,
                                    quantile_directions=split.quantile_directions, toy_scorer=scorers.get(i))
            if not isfinite(report['score']):
                raise ValueError(f'{name} 第 {step} 步的 t=2 验证分数须为有限数')
            models.append(fitted)
            reports.append(report)

        row = RankedCandidate(name, step, mean(r['score'] for r in reports), tuple(reports))
        if best is None or row.sort_key < best.sort_key:
            best = row
            winning_models = tuple(models)
        ranking.append(row)

    return DriftSelection(tuple(sorted(ranking, key=lambda row: row.sort_key)), winning_models)
