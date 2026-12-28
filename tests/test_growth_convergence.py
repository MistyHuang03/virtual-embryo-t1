"""验收硬类型增长优化及多路径采样质量。"""

from dataclasses import replace
import unittest

import torch
from torch.nn import functional as F

from embryo_dynamics.contracts import Snapshot
from embryo_dynamics.drift.affine import AffineMotion
from embryo_dynamics.growth.converge import fit_converged_type_constant
from embryo_dynamics.growth.estimate import GrowthEstimator, GrowthFitConfig
from embryo_dynamics.train import FitConfig, FittedDynamics


class HardMotion(AffineMotion):
    def type_probs(self, z):
        return F.one_hot((z[:, 0] > 0).long(), num_classes=2).to(z)


class GrowthConvergenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        z = torch.tensor([[-2.0], [2.0]], dtype=torch.float64)
        self.source = Snapshot(z, torch.tensor([0, 1]), 0, 'test/hard-growth', ('A', 'B'))
        self.motion = FittedDynamics(HardMotion(1, 2, 2).double(),
                                     FitConfig(max_step=.25, diffusion=0),
                                     self.source.representation_id, self.source.type_vocab, (1.0,), {})
        self.config = GrowthFitConfig('type_constant', rate_penalty=0)

    def test_continued_fit_recovers_interior_contrast(self):
        target = replace(self.source, time=1, sample_weight=self.source.z.new_tensor([.2, .8]))
        estimator = GrowthEstimator(self.motion, (self.source, target), seed=10)
        adam = estimator.fit(replace(self.config, steps=1))
        continued = fit_converged_type_constant(estimator, self.config,
                                               initial_rates=adam.growth_rate(self.source.z))
        expected = self.source.z.new_tensor(4).log()
        torch.testing.assert_close(continued.growth_rate(self.source.z).diff().squeeze(), expected)
        self.assertLess(continued.history['objective'][-1], adam.history['objective'][-1])
        self.assertLessEqual(continued.history['projected_gradient_inf'][-1], 1e-8)

    def test_box_boundary_has_zero_projected_gradient(self):
        target = replace(self.source, time=1, sample_weight=self.source.z.new_tensor([.99, .01]))
        estimator = GrowthEstimator(self.motion, (self.source, target), seed=11)
        fitted = fit_converged_type_constant(estimator, self.config)
        rates = fitted.growth_rate(self.source.z)
        self.assertTrue((rates.abs() < 1).all())
        torch.testing.assert_close(rates, rates.new_tensor([1, -1]))
        self.assertGreater(fitted.history['rate_gradient_inf'][-1], .01)
        self.assertLessEqual(fitted.history['projected_gradient_inf'][-1], 1e-8)

    def test_multiple_paths_keep_first_path_and_each_source_mass(self):
        motion = replace(self.motion, config=replace(self.motion.config, diffusion=.015))
        source = replace(self.source, sample_weight=self.source.z.new_tensor([.3, .7]))
        target = replace(self.source, time=1)
        single = GrowthEstimator(motion, (source, target), seed=10)
        multiple = GrowthEstimator(motion, (source, target), seed=10, paths_per_source=3)
        final = multiple.bank.end_z.reshape(3, 2, 1)
        torch.testing.assert_close(final[0], single.bank.end_z, rtol=0, atol=0)
        self.assertFalse(torch.equal(final[0], final[1]))
        torch.testing.assert_close(multiple.bank.log_weight.exp().reshape(3, 2).sum(0), source.sample_weight)
