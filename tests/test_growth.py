"""v0.3.0 的质量、梯度、分层抽样和兼容性检查。"""

from dataclasses import replace
from math import atanh, log
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.nn.functional as F

from embryo_dynamics.contracts import ParticleState, Prediction, Snapshot
from embryo_dynamics.data import StratifiedSampler, type_masses
from embryo_dynamics.losses import joint_mmd_squared, sinkhorn_divergence
from embryo_dynamics.models import RelativeGrowth
from embryo_dynamics.predict import predict, sample_prediction
from embryo_dynamics.solver import simulate
from embryo_dynamics.train import FitConfig, fit, load_checkpoint, save_checkpoint


class GrowthTests(unittest.TestCase):
    def setUp(self):
        self.z = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)
        self.labels = torch.tensor([0, 1])
        self.source = Snapshot(self.z, self.labels, 0.0, 'fixture/growth', ('a', 'b'))
        self.growth = RelativeGrowth(1.0, self.z.new_tensor([0.5, 0.5]))

    def test_relative_rates_match_analytic_growth_and_center_on_reference(self):
        torch.testing.assert_close(self.growth.type_rates(), self.z.new_zeros(2))
        eta = atanh(log(2) / 2)
        with torch.no_grad():
            self.growth.logits.copy_(self.z.new_tensor([-eta, eta]))
        self.growth.requires_grad_(False)
        self.assertAlmostEqual(float(self.growth.reference_mass @ self.growth.type_rates()), 0)
        initial = ParticleState.from_snapshot(self.source)
        rates = lambda z: self.growth(F.one_hot((z[:, 0] > 0).long(), num_classes=2).to(z.dtype))
        result = simulate(initial, (1, 2, 4), torch.zeros_like, growth_rate=rates)
        for time, expected in ((1, 2 / 3), (2, 4 / 5), (4, 16 / 17)):
            self.assertAlmostEqual(float(result[time].weight[1]), expected)
            torch.testing.assert_close(result[time].z, initial.z)

    def test_global_normalization_over_branch_rows_and_common_shift(self):
        branches = torch.tensor([0, 1, 0, 1])
        mass = self.z.new_tensor([0.1, 0.4, 0.3, 0.2])
        initial = ParticleState(self.z.repeat_interleave(2, dim=0), mass.log(), 0.0, branches)
        rates = self.z.new_tensor([-0.4, 0.0, 0.7, 0.3])
        first, second = [simulate(initial, [2.0], torch.zeros_like, growth_rate=lambda z: rates + shift)[2.0]
                         for shift in (0, 2)]
        expected = mass * (2 * rates).exp()
        torch.testing.assert_close(first.weight, expected / expected.sum())
        torch.testing.assert_close(first.weight, second.weight, atol=1e-14, rtol=0)
        self.assertTrue(torch.equal(first.branch, branches))
        self.assertNotAlmostEqual(float(first.weight[:2].sum()), 0.5)

    def test_sinkhorn_and_joint_loss_backpropagate_through_growth_mass(self):
        q = self.z.new_tensor([[1, 0], [0, 1]])
        w_target = self.z.new_tensor([0.3, 0.7])
        initial = ParticleState.from_snapshot(self.source)

        def losses():
            end = simulate(initial, [1.0], torch.zeros_like, growth_rate=lambda z: self.growth(q), max_step=0.25)[1.0]
            return [sinkhorn_divergence(end.z, end.weight, self.z, w_target, epsilon=0.5, iterations=32),
                    joint_mmd_squared(end.z, end.weight, q, self.z, w_target, q, (1.0,))]

        values = losses()
        grads = [torch.autograd.grad(value, self.growth.logits, retain_graph=True)[0][1] for value in values]
        with torch.no_grad():
            self.growth.logits[1] = 1e-5
            plus = losses()
            self.growth.logits[1] = -1e-5
            minus = losses()
        for grad, high, low in zip(grads, plus, minus):
            self.assertLess(float(grad), -1e-3)
            torch.testing.assert_close(grad, (high - low) / 2e-5, rtol=1e-6, atol=1e-8)

    def test_stratified_sampling_restores_weighted_type_mass(self):
        labels = torch.tensor([0, 0, 0, 1, 2, 3])
        mass = self.z.new_tensor([0.5, 0.2, 0, 0.25, 0.05, 0])
        sampler = StratifiedSampler(labels, mass, 4, 8)
        draws = sampler.draw(torch.Generator().manual_seed(11))
        torch.testing.assert_close(torch.bincount(labels[draws], minlength=4), torch.tensor([3, 3, 2, 0]))
        self.assertTrue((mass[draws] > 0).all())
        torch.testing.assert_close(type_masses(labels[draws], sampler.weight, 4), self.z.new_tensor([0.7, 0.25, 0.05, 0]))
        with self.assertRaisesRegex(ValueError, '覆盖所有正质量类型'):
            StratifiedSampler(labels, mass, 4, 2)

    def test_terminal_sampling_keeps_positions_and_types_paired(self):
        prediction = Prediction(self.z, self.z.new_tensor([0.2, 0.8]), self.z.new_tensor([[1, 0], [0.25, 0.75]]),
                                4.0, 'fixture/growth', ('a', 'b'))
        first, second = [sample_prediction(prediction, 4096, 19) for _ in range(2)]
        self.assertTrue(torch.equal(first.z, second.z))
        self.assertTrue(torch.equal(first.cell_type, second.cell_type))
        self.assertTrue((first.cell_type[first.z[:, 0] < 0] == 0).all())
        self.assertAlmostEqual(float((first.cell_type == 1).double().mean()), 0.6, delta=0.025)
        self.assertEqual((first.time, first.representation_id, first.type_vocab),
                         (prediction.time, prediction.representation_id, prediction.type_vocab))
        with self.assertRaisesRegex(ValueError, 'n_samples'):
            sample_prediction(prediction, 0, 1)

    def test_weighted_sde_checkpoint_and_requested_particle_count(self):
        cfg = FitConfig(batch_size=8, readout_steps=10, warmup_steps=1, joint_steps=3, sinkhorn_iterations=4,
                        max_step=0.5, growth_rate_bound=1.0, diffusion=0.01, balance_types=True)
        observed = replace(self.source, time=1.0, sample_weight=self.z.new_tensor([1, 3]))
        fitted = fit((self.source, observed), cfg)
        self.assertEqual(len(fitted.history['growth_shrinkage']), 3)
        self.assertGreater(float(fitted.growth.type_rates().abs().max()), 1e-5)
        initial = predict(fitted, observed, [2, 4], seed=4, n_particles=11)
        with TemporaryDirectory() as temp:
            checkpoint = Path(temp) / 'growth.pt'
            save_checkpoint(fitted, checkpoint)
            recovered = load_checkpoint(checkpoint)
        restored = predict(recovered, observed, [2, 4], seed=4, n_particles=11)
        for time, state in restored.items():
            self.assertEqual(state.z.shape, (11, 1))
            self.assertGreater(float(state.weight.std()), 0)
            for field in ('z', 'weight', 'type_probs'):
                torch.testing.assert_close(getattr(state, field), getattr(initial[time], field), atol=0, rtol=0)

    def test_legacy_motion_checkpoint_defaults_to_zero_growth(self):
        observed = replace(self.source, time=1.0)
        cfg = FitConfig(batch_size=4, readout_steps=1, warmup_steps=1, joint_steps=0, sinkhorn_iterations=2)
        fitted = fit((self.source, observed), cfg)
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'motion.pt'
            save_checkpoint(fitted, path)
            payload = torch.load(path, weights_only=True)
            payload['format'] = 1
            payload['software_version'] = '0.2.0'
            del payload['growth']
            for key in ('growth_rate_bound', 'growth_learning_rate', 'growth_shrinkage', 'balance_types'):
                del payload['config'][key]
            torch.save(payload, path)
            legacy = load_checkpoint(path)
        self.assertIsNone(legacy.growth)
        expected = predict(fitted, observed, [2], seed=7)[2]
        restored = predict(legacy, observed, [2], seed=7)[2]
        for field in ('z', 'weight', 'type_probs'):
            torch.testing.assert_close(getattr(expected, field), getattr(restored, field), atol=0, rtol=0)
