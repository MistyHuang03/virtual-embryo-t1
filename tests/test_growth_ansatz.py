import tempfile
from dataclasses import replace
import unittest
from pathlib import Path

import torch

from embryo_dynamics.contracts import ParticleState, Snapshot
from embryo_dynamics.drift.affine import AffineMotion
from embryo_dynamics.growth.estimate import GrowthEstimator, GrowthFitConfig
from embryo_dynamics.growth.registry import BoundedGrowth
from embryo_dynamics.predict import predict
from embryo_dynamics.solver import simulate
from embryo_dynamics.train import FitConfig, FittedDynamics, load_checkpoint, save_checkpoint


class GrowthAnsatzTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        z = torch.zeros((2, 30), dtype=torch.float64)
        z[:, 0] = z.new_tensor([-1, 1])
        labels = torch.tensor([0, 1])
        vocab = ('A', 'B')
        self.source = Snapshot(z, labels, 0, 'test/growth-30d', vocab)
        self.target = Snapshot(z.clone(), labels, 1, self.source.representation_id, vocab, z.new_tensor([0.7, 0.3]))
        motion = AffineMotion(30, 2, 2).double()
        with torch.no_grad():
            first, _, last = motion.type_readout
            first.weight.zero_()
            first.bias.zero_()
            first.weight[:, 0] = z.new_tensor([-4, 4])
            last.weight.copy_(5 * torch.eye(2, dtype=z.dtype))
            last.bias.zero_()
        config = FitConfig(drift='affine', hidden_dim=2, max_step=0.25, warmup_steps=1, joint_steps=0)
        self.fitted = FittedDynamics(motion, config, self.source.representation_id, vocab, (1.0,), {})

    def test_pure_weight_fit_and_format_five_reload(self):
        estimator = GrowthEstimator(self.fitted, (self.source, self.target), seed=5, feature_count=8)
        opts = dict(steps=150, learning_rate=0.045, joint_strength=0, rate_penalty=0)
        fits = {name: estimator.fit(GrowthFitConfig(name, cap=cap, **opts)) for name, cap in
                (('zero_relative', 0), ('type_constant', 1), ('type_linear', 1))}
        self.assertTrue(all(p.requires_grad for p in self.fitted.motion.parameters()))
        initial = self.source.z
        for name, model in fits.items():
            with self.subTest(ansatz=name), tempfile.TemporaryDirectory() as folder:
                self.assertEqual(sum(p.numel() for p in model.growth.parameters()),
                                 {'zero_relative': 0, 'type_constant': 2, 'type_linear': 32}[name])
                self.assertTrue(all(not p.requires_grad for p in model.motion.parameters()))
                checkpoint = Path(folder) / 'model.pt'
                save_checkpoint(model, checkpoint)
                loaded = load_checkpoint(checkpoint)
                torch.testing.assert_close(model.growth_rate(initial), loaded.growth_rate(initial), rtol=0, atol=0)
                prediction = predict(loaded, self.source, (1,), seed=5)[1]
                torch.testing.assert_close(prediction.z, initial, rtol=0, atol=0)
                if name != 'zero_relative':
                    torch.testing.assert_close(prediction.weight, self.target.sample_weight, atol=2e-4, rtol=0)
                    expected = torch.log(initial.new_tensor(7 / 3))
                    torch.testing.assert_close(-loaded.growth_rate(initial).diff().squeeze(), expected,
                                               atol=1e-3, rtol=0)

    def test_cached_path_agrees_with_solver_on_nonuniform_mass_and_shift(self):
        source = replace(self.source, sample_weight=self.source.z.new_tensor([0.4, 0.6]))
        motion = replace(self.fitted, config=replace(self.fitted.config, diffusion=0.01))
        estimator = GrowthEstimator(motion, (source, self.target), seed=5, feature_count=8)
        model = estimator.fit(GrowthFitConfig('type_linear', steps=6))
        bank = estimator.bank
        with torch.no_grad():
            state = ParticleState.from_snapshot(source)
            rates = model.growth(bank.left_z, bank.left_q)
            cached = bank.weight(rates)
            for shift in (-4, 0, 3):
                shifted = simulate(state, (1,), model.motion, max_step=0.25, diffusion=0.01,
                                   generator=torch.Generator().manual_seed(5),
                                   growth_rate=lambda z: model.growth_rate(z) + shift)[1]
                torch.testing.assert_close(cached, shifted.weight)
                torch.testing.assert_close(bank.end_z, shifted.z, rtol=0, atol=0)
            torch.testing.assert_close(bank.occupation().sum(1), torch.ones_like(state.weight))

    def test_score_then_bound_gradient_and_nesting(self):
        z = self.source.z
        q = z.new_tensor([[0.2, 0.8], [0.7, 0.3]])
        mean, scale = torch.zeros_like(z[0]), torch.full_like(z[0], 2)
        fields = [BoundedGrowth(name, 0.5, mean, scale, 2) for name in ('type_constant', 'type_linear')]
        with torch.no_grad():
            for field in fields:
                field.score.type_scores.copy_(z.new_tensor([-0.4, 0.8]))
        g1, g2 = fields
        expected = 0.5 * torch.tanh(q @ g1.score.type_scores / 0.5)
        torch.testing.assert_close(g1(z, q), expected)
        torch.testing.assert_close(g2(z, q), g1(z, q))
        loss = lambda: (g2(z, q).softmax(0) @ z[:, 0] - 0.3).square()
        param = g2.score.feature_scores
        gradient = torch.autograd.grad(loss(), param)[0][0]
        with torch.no_grad():
            param[0] = 1e-5
            plus = loss()
            param[0] = -1e-5
            minus = loss()
        torch.testing.assert_close(gradient, (plus - minus) / 2e-5, rtol=1e-7, atol=1e-9)
        self.assertGreater(gradient.abs().item(), 1e-3)


if __name__ == '__main__':
    unittest.main()
