"""用已知平移核对自动选型、跨组评分与并列规则。"""

from pathlib import Path
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest

import torch

from embryo_dynamics.contracts import Snapshot
from embryo_dynamics.drift.affine import AffineMotion
from embryo_dynamics.predict import predict
from embryo_dynamics.selection import ValidationSplit, select_drift
from embryo_dynamics.train import FitConfig, FittedDynamics, save_checkpoint


def translation(velocity):
    motion = AffineMotion(1, 1, 2).double()
    with torch.no_grad():
        motion.affine.bias.fill_(velocity)
    motion.eval().requires_grad_(False)
    return FittedDynamics(motion, FitConfig(drift='affine', hidden_dim=2, max_step=1),
                          'translation', ('A',), (1.0,), {})


def validation_split(velocity):
    z = torch.arange(4, dtype=torch.float64).reshape(-1, 1)
    labels = torch.zeros(len(z), dtype=torch.int64)
    snaps = [Snapshot(z + time * velocity, labels, time, 'translation', ('A',)) for time in (0, 1, 2)]
    return ValidationSplit(*snaps, torch.ones((1, 1), dtype=z.dtype), 17)


class AutoSelectionTests(unittest.TestCase):
    def test_ranks_paired_splits_and_returns_predictable_checkpoint(self):
        splits = (validation_split(1), validation_split(2))
        first, second = translation(1), translation(2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'first.pt'
            save_checkpoint(first, path)
            candidates = {('one_split_only', 10): (first, translation(0)),
                          ('accurate', 10): (path, second)}
            result = select_drift(candidates, splits, max_step=.25)

        self.assertEqual(result.ranking[0].name, 'accurate')
        self.assertEqual(result.ranking[0].score, 0.0)
        self.assertEqual(result.ranking[1].validation[0]['score'], 0.0)
        self.assertGreater(result.ranking[1].score, 0.0)
        self.assertEqual(first.config.max_step, 1)
        for model, split in zip(result.models, splits):
            self.assertEqual(model.config.max_step, .25)
            forecast = predict(model, split.observed_1, (2,), seed=17)[2]
            torch.testing.assert_close(forecast.z, split.validation_2.z, atol=0, rtol=0)

    def test_equal_scores_prefer_earlier_steps_then_name(self):
        fitted = translation(1)
        split = validation_split(1)
        candidates = {key: (fitted,) for key in [('a', 20), ('b', 10), ('a', 10)]}
        result = select_drift(candidates, (split,), max_step=.25)
        self.assertEqual([(r.name, r.checkpoint_step) for r in result.ranking], [('a', 10), ('b', 10), ('a', 20)])
        with self.assertRaisesRegex(ValueError, '模型数须与验证组数一致'):
            select_drift({('a', 10): (fitted,)}, (split, split), max_step=.25)

    def test_restart_score_adds_fixed_direction_quantile_errors(self):
        split = validation_split(1)
        candidates = {('wrong', 10): (translation(2),)}
        base = select_drift(candidates, (split,), max_step=.25, primary='restart').ranking[0]
        shaped = replace(split, quantile_directions=split.directions)
        result = select_drift(candidates, (shaped,), max_step=.25, primary='restart').ranking[0]
        self.assertEqual(result.validation[0]['path_12']['conditional_quantile_rmse'], {'A': 1.})
        self.assertEqual(result.score, base.score + .5)
