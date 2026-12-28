"""覆盖冷启动、独立 AdamW 参数组与重启验证指标。"""

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from embryo_dynamics.contracts import Snapshot
from embryo_dynamics.growth.estimate import GrowthFitConfig
from embryo_dynamics.growth.joint import fit_joint_growth
from embryo_dynamics.selection import ValidationSplit, select_drift
from embryo_dynamics.train import FitConfig, initialize_dynamics


class JointGridTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        z = torch.tensor([[-1.3, -.2], [-.6, .4], [.7, -.5], [1., .4]], dtype=torch.float64)
        kind = torch.tensor([0, 0, 1, 1])
        self.source = Snapshot(z, kind, 0, 'test/joint-grid', ('A', 'B'))
        self.target = replace(self.source, z=z + .2, time=1)
        self.snapshots = self.source, self.target
        self.config = FitConfig(drift='affine', hidden_dim=4, readout_steps=2, max_step=.5)
        self.initial = initialize_dynamics(self.snapshots, self.config)

    def test_shared_readout_and_zero_initial_growth(self):
        other = initialize_dynamics(self.snapshots, replace(self.config, drift='gmr_affine'),
                                    type_readout=self.initial.motion.type_readout)
        torch.testing.assert_close(self.initial.motion.type_probs(self.source.z), other.motion.type_probs(self.source.z))
        self.assertIsNot(self.initial.motion.type_readout, other.motion.type_readout)

        starting_fields = []

        def observe(step, fitted):
            if step == 0:
                starting_fields.append(fitted.motion(self.source.z).detach())
                r = fitted.growth_rate(self.source.z)
                torch.testing.assert_close(r, torch.zeros_like(r), rtol=0, atol=0)

        for family, cap in [('zero_relative', 0), ('type_constant', 1), ('type_linear', 1)]:
            fit_joint_growth(self.initial, self.snapshots, GrowthFitConfig(family, cap=cap, steps=1),
                             seed=3, feature_count=8, optimizer_name='adamw', on_checkpoint=observe)
        for field in starting_fields[1:]:
            torch.testing.assert_close(field, starting_fields[0], rtol=0, atol=0)

    def test_adamw_groups_and_decay_schedule(self):
        optimizer = torch.optim.AdamW
        groups = []
        lrs = []

        def new_adamw(parameters):
            groups.extend(group['weight_decay'] for group in parameters)
            instance = optimizer(parameters)

            def record(opt, *_):
                lrs.append([group['lr'] for group in opt.param_groups])

            instance.register_step_pre_hook(record)
            return instance

        with patch('torch.optim.AdamW', side_effect=new_adamw):
            fit_joint_growth(self.initial, self.snapshots, GrowthFitConfig('type_linear', steps=3, learning_rate=.02),
                             seed=3, feature_count=8, optimizer_name='adamw', drift_weight_decay=.01,
                             drift_learning_rate=.006, decay_steps=(1,), decay_factor=.5)
        self.assertEqual(groups, [.01, 0.])
        self.assertEqual(lrs, [[.006, .02], [.003, .01], [.003, .01]])

    def test_restart_ranks_by_deployment_path(self):
        split = ValidationSplit(self.source, self.target, replace(self.target, time=2),
                                self.target.z.new_tensor([[1., 0.]]), 3)
        candidates = {('good_restart', 2): (self.initial,), ('good_continuous', 2): (self.initial,)}

        def metrics(values):
            return [dict(sliced_w2=value, type_tv=0., conditional_sliced_w2={}) for value in values]

        for mode, expected in [('restart', 'good_restart'), ('equal', 'good_continuous')]:
            with patch('embryo_dynamics.selection.score_sliced', side_effect=metrics([1., 9., 2., 0.])):
                ranking = select_drift(candidates, (split,), max_step=.5, primary=mode).ranking
            self.assertEqual(ranking[0].name, expected)
            self.assertIn('path_02', ranking[0].validation[0])
