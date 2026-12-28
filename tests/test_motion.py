"""v0.2.0 训练、预测与评分的梯度和兼容性回归。"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from embryo_dynamics.contracts import ParticleState, Snapshot
from embryo_dynamics.evaluate import sliced_wasserstein2
from embryo_dynamics.losses import conditional_mmd_squared, joint_mmd_squared, sinkhorn_divergence
from embryo_dynamics.models import Motion
from embryo_dynamics.predict import predict
from embryo_dynamics.solver import simulate
from embryo_dynamics.train import FitConfig, fit, load_checkpoint, save_checkpoint


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.x = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64)
        self.labels = torch.tensor([0, 0, 1])
        self.start = Snapshot(self.x, self.labels, 0.0, 'fixture/1d', ('low', 'high'))
        self.end = replace(self.start, z=self.x + 0.3, time=1.0)
        self.weight = self.x.new_full((3,), 1 / 3)

    def test_sinkhorn_has_weight_and_location_gradients(self):
        logits = self.x.new_zeros(3, requires_grad=True)
        x = self.x.clone().requires_grad_()
        loss = sinkhorn_divergence(x, logits.softmax(0), self.end.z, self.weight, epsilon=0.2, iterations=24)
        grad_x, grad_weight = torch.autograd.grad(loss, (x, logits))
        for grad in (grad_x, grad_weight):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().max()), 1e-4)

    def test_conditional_mmd_ignores_proportions_and_downweights_sparse_targets(self):
        qx = self.x.new_tensor([[.8, .2, 0], [.4, .6, 0], [.2, .8, 0]]).requires_grad_()
        qy = self.x.new_tensor([[1, 0, 0], [1, 0, 0], [0, 1, 0]])
        x = self.x.clone().requires_grad_()
        y = self.end.z
        types_rescaled = qx * self.x.new_tensor([.25, 4, 1])
        args = (y, self.weight, qy, (.2, 1., 2.))
        base = conditional_mmd_squared(x, self.weight, qx, *args, min_ess=1)
        shifted = conditional_mmd_squared(x, self.weight, types_rescaled, *args, min_ess=1)
        torch.testing.assert_close(base, shifted)
        reduced = conditional_mmd_squared(x, self.weight, qx, *args, min_ess=16)
        self.assertLess(float(reduced), float(base))
        for grad in torch.autograd.grad(reduced, (x, qx)):
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(float(grad.norm()), 0)

    def test_sinkhorn_zero_mass_and_identical_measure(self):
        support_mass = self.x.new_tensor([0, 0, 1])
        reference = self.x.new_tensor([[3.0]])
        loss = sinkhorn_divergence(self.x, support_mass, reference, self.x.new_ones(1), epsilon=0.2, iterations=16)
        self.assertAlmostEqual(float(loss), 4.0)
        loss = sinkhorn_divergence(self.x, self.weight, self.x, self.weight, epsilon=0.2, iterations=16)
        self.assertAlmostEqual(float(loss), 0.0)

    def test_joint_loss_notices_wrong_feature_type_association(self):
        coords = self.x[[0, 2]]
        labels = torch.eye(2, dtype=coords.dtype)
        weight = coords.new_full((2,), 0.5)
        correct = joint_mmd_squared(coords, weight, labels, coords, weight, labels, (1.0,))
        swapped = joint_mmd_squared(coords, weight, labels.flip(0), coords, weight, labels, (1.0,))
        self.assertAlmostEqual(float(correct), 0.0)
        self.assertGreater(float(swapped), 0.5)

    def test_frozen_type_channel_backpropagates_through_fixed_noise_sde(self):
        motion = Motion(1, 2, 1).double()
        with torch.no_grad():
            motion.type_readout[0].weight.fill_(1)
            motion.type_readout[0].bias.zero_()
            motion.type_readout[-1].weight.copy_(self.x.new_tensor([[-1], [1]]))
            motion.type_readout[-1].bias.zero_()
        motion.type_readout.requires_grad_(False)
        noise = torch.randn((4, 3, 1), dtype=self.x.dtype, generator=torch.Generator().manual_seed(23))
        initial = ParticleState.from_snapshot(self.start)

        def type_objective(shift):
            state = simulate(initial, [1.0], lambda z: shift.expand_as(z), diffusion=0.03,
                             max_step=0.25, standard_noise=noise)[1.0]
            # 只通过类型概率连接损失和模拟位置。
            probs = motion.type_probs(state.z)
            return (state.weight * probs[:, 1]).sum()

        shift = self.x.new_tensor(0.2, requires_grad=True)
        loss = type_objective(shift)
        loss.backward()
        finite_diff = (type_objective(shift.detach() + 1e-5) - type_objective(shift.detach() - 1e-5)) / 2e-5
        self.assertGreater(float(shift.grad.abs()), 1e-3)
        torch.testing.assert_close(shift.grad, finite_diff, rtol=1e-7, atol=1e-9)
        self.assertTrue(all(p.grad is None for p in motion.type_readout.parameters()))

    def test_sliced_wasserstein_integrates_empirical_weights(self):
        x = self.x.new_tensor([[-1], [3], [99]])
        w = self.x.new_tensor([0.25, 0.75, 0])
        score = sliced_wasserstein2(x, w, self.x.new_zeros((1, 1)), self.x.new_ones(1), self.x.new_ones((1, 1)))
        self.assertAlmostEqual(float(score), 7**0.5)

    def test_fit_save_reload_and_predict_from_supplied_state(self):
        cfg = FitConfig(batch_size=4, readout_steps=2, warmup_steps=1, joint_steps=1,
                        sinkhorn_iterations=2, diffusion=0.03, max_step=0.5)
        source_with_zero_mass = replace(self.start, sample_weight=self.x.new_tensor([0, 1, 3]))
        rng_before = torch.random.get_rng_state()
        fitted = fit((source_with_zero_mass, self.end), cfg)
        torch.testing.assert_close(torch.random.get_rng_state(), rng_before)
        self.assertEqual(len(fitted.history['joint_mmd_squared']), 1)
        self.assertTrue(all(not p.requires_grad for p in fitted.motion.type_readout.parameters()))
        forecast = predict(fitted, self.end, [2, 4], seed=17)
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'model.pt'
            save_checkpoint(fitted, path)
            reloaded = load_checkpoint(path)
            restored = predict(reloaded, self.end, [2, 4], seed=17)
        self.assertEqual(list(restored), [2.0, 4.0])
        for time in restored:
            torch.testing.assert_close(restored[time].z, forecast[time].z, rtol=0, atol=0)
            torch.testing.assert_close(restored[time].type_probs, forecast[time].type_probs, rtol=0, atol=0)
        different_source = replace(self.end, z=self.end.z + 2, sample_weight=self.x.new_tensor([0, 1, 3]))
        changed = predict(reloaded, different_source, [2], seed=17)[2]
        self.assertFalse(torch.equal(restored[2].z, changed.z))
        torch.testing.assert_close(changed.weight, self.x.new_tensor([0, 0.25, 0.75]))
        with self.assertRaisesRegex(ValueError, '类型列顺序'):
            predict(reloaded, replace(self.end, type_vocab=('high', 'low')), [2], seed=17)

    def test_fit_rejects_future_time_and_coordinate_mismatch(self):
        with self.assertRaisesRegex(ValueError, 't=0 和 t=1'):
            fit((self.start, replace(self.end, time=2.0)), FitConfig())
        with self.assertRaisesRegex(ValueError, '潜坐标标识'):
            fit((self.start, replace(self.end, representation_id='other')), FitConfig())


if __name__ == '__main__':
    unittest.main()
