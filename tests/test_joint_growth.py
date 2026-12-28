"""联合漂移、增长使用同一个可微带权求解器。"""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from embryo_dynamics.contracts import Snapshot
from embryo_dynamics.drift.affine import AffineMotion
from embryo_dynamics.growth.estimate import GrowthEstimator, GrowthFitConfig
from embryo_dynamics.growth.joint import fit_joint_growth
from embryo_dynamics.predict import predict
from embryo_dynamics.train import FitConfig, FittedDynamics, load_checkpoint, save_checkpoint


class JointGrowthTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        z = torch.tensor([[-1.2], [-1.0], [.9], [1.2]], dtype=torch.float64)
        cells = torch.tensor([0, 0, 1, 1])
        self.source = Snapshot(z, cells, 0, 'test/joint', ('A', 'B'), z.new_tensor([.4, .35, .1, .15]))
        self.target = replace(self.source, time=1, z=z + .5,
                              sample_weight=z.new_tensor([.12, .13, .3, .45]))
        motion = AffineMotion(1, 2, 2).double()
        with torch.no_grad():
            first, _, last = motion.type_readout
            first.weight.copy_(z.new_tensor([[-2], [2]]))
            first.bias.zero_()
            last.weight.copy_(3 * torch.eye(2, dtype=z.dtype))
            last.bias.zero_()
        self.motion = FittedDynamics(motion, FitConfig(drift='affine', hidden_dim=2, max_step=.25, diffusion=.01),
                                     self.source.representation_id, self.source.type_vocab, (.5, 1, 2), {})
        self.cfg = GrowthFitConfig('type_constant', steps=12)
        self.snapshots = self.source, self.target

    def test_joint_updates_both_and_reloads(self):
        fixed = GrowthEstimator(self.motion, self.snapshots, seed=22).fit(self.cfg)
        scores = fixed.growth.score.type_scores.detach().clone()
        affine = fixed.motion.affine.bias.detach().clone()
        fitted = fit_joint_growth(fixed, self.snapshots, self.cfg, seed=22, drift_learning_rate=.015)
        for key in ('objective', 'composition_ce', 'joint_mmd_squared', 'rate_variance'):
            self.assertAlmostEqual(fitted.history[key][0], fixed.history[key][-1], places=12)
        self.assertGreater(fitted.history['drift_gradient_norm'][0], 0)
        self.assertGreater(fitted.history['growth_gradient_norm'][0], 0)
        self.assertLess(fitted.history['objective'][-1], fitted.history['objective'][0])
        self.assertFalse(torch.equal(fitted.motion.affine.bias, affine))
        self.assertFalse(torch.equal(fitted.growth.score.type_scores, scores))
        torch.testing.assert_close(fixed.growth.score.type_scores, scores, rtol=0, atol=0)
        torch.testing.assert_close(fixed.motion.affine.bias, affine, rtol=0, atol=0)
        for observed, expected in zip(fitted.motion.type_readout.parameters(),
                                      fixed.motion.type_readout.parameters(), strict=True):
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            self.assertIsNone(observed.grad)
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / 'joint.pt'
            save_checkpoint(fitted, checkpoint)
            original = predict(fitted, self.source, (1.,), seed=42)[1.]
            restored = predict(load_checkpoint(checkpoint), self.source, (1.,), seed=42)[1.]
            for name in ('z', 'weight', 'type_probs'):
                torch.testing.assert_close(getattr(original, name), getattr(restored, name), rtol=0, atol=0)

    def test_common_noise_finite_difference_for_both_channels(self):
        cfg = replace(self.cfg, steps=1)
        start = GrowthEstimator(self.motion, self.snapshots, seed=22).fit(self.cfg)
        gradients = []

        def record(step, fitted):
            if step == 0:
                gradients.extend((float(fitted.motion.affine.bias.grad[0]),
                                  float(fitted.growth.score.type_scores.grad[0])))

        fit_joint_growth(start, self.snapshots, cfg, seed=22, on_checkpoint=record)
        h = 1e-5
        for i, autodiff in enumerate(gradients):
            losses = []
            for direction in (-1, 1):
                displaced = deepcopy(start)
                parameter = (displaced.motion.affine.bias, displaced.growth.score.type_scores)[i]
                with torch.no_grad():
                    parameter[0] += direction * h
                evaluated = fit_joint_growth(displaced, self.snapshots, cfg, seed=22)
                losses.append(evaluated.history['objective'][0])
            self.assertGreater(abs(autodiff), 1e-6)
            self.assertAlmostEqual(autodiff, (losses[1] - losses[0]) / (2 * h), places=8)
        self.assertEqual(len(gradients), 2)

    def test_shape_loss_is_added_to_the_same_snapshot_objective(self):
        cfg = GrowthFitConfig('zero_relative', cap=0, steps=1)
        ablated = fit_joint_growth(self.motion, self.snapshots, cfg, seed=22)
        initial = replace(self.motion, config=replace(self.motion.config, shape_strength=.5))
        shaped = fit_joint_growth(initial, self.snapshots, cfg, seed=22)
        shape = shaped.history['conditional_mmd_squared'][0]
        self.assertGreater(shape, 0)
        self.assertAlmostEqual(shaped.history['objective'][0], ablated.history['objective'][0] + .5 * shape)
        self.assertNotEqual(shaped.history['drift_gradient_norm'][0], ablated.history['drift_gradient_norm'][0])
        self.assertEqual(shaped.history['growth_gradient_norm'], [0., 0.])

    def test_frozen_drift_and_zero_growth_controls(self):
        growth_only = fit_joint_growth(self.motion, self.snapshots, self.cfg, seed=22, drift_learning_rate=0)
        self.assertEqual(max(growth_only.history['drift_gradient_norm']), 0)
        self.assertGreater(max(growth_only.history['growth_gradient_norm']), 0)
        torch.testing.assert_close(growth_only.motion.affine.weight, self.motion.motion.affine.weight,
                                   rtol=0, atol=0)
        drift_only = fit_joint_growth(self.motion, self.snapshots, replace(self.cfg, ansatz='zero_relative', cap=0),
                                      seed=22, drift_learning_rate=.015)
        self.assertEqual(max(drift_only.history['growth_gradient_norm']), 0)
        self.assertGreater(max(drift_only.history['drift_gradient_norm']), 0)
        torch.testing.assert_close(drift_only.growth_rate(self.source.z), torch.zeros_like(self.source.z[:, 0]),
                                   rtol=0, atol=0)
