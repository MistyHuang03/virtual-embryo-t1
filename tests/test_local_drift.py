"""验证锚点延拓、区域质量、尾层权重和公开入口的重载。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from embryo_dynamics.contracts import Snapshot
from embryo_dynamics.data import StratifiedSampler
from embryo_dynamics.losses import region_discrepancies
from embryo_dynamics.models import LocalMotion
from embryo_dynamics.predict import predict
from embryo_dynamics.train import FitConfig, fit, load_checkpoint, save_checkpoint


class LocalDriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_far_field_is_finite_and_matches_gaussian_gate_near_anchors(self):
        anchors = torch.tensor([[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
        model = LocalMotion(anchors, anchors.new_tensor(0.5), anchors.new_tensor(2.0), 2, 8)
        with torch.no_grad():
            model.raw_velocity.copy_(anchors * 2)
        near = anchors / 2
        gaussian = (-torch.cdist(near, anchors).square() / 0.5).exp()
        expected = (gaussian / gaussian.sum(1, keepdim=True)) @ model.anchor_velocity()
        torch.testing.assert_close(model(near), expected)
        far = model(anchors[[0, 2]] * 1e8)
        self.assertTrue(torch.isfinite(far).all())
        self.assertTrue((far.norm(dim=1) <= model.speed_limit).all())
        torch.testing.assert_close(far, model.anchor_velocity()[[0, 2]])

    def test_tail_draws_preserve_each_layers_observed_weight(self):
        layers = torch.tensor([0, 0, 1, 1, 1])
        weights = torch.tensor([0.88, 0.06, 0.02, 0.04, 0.0], dtype=torch.float64)
        sampler = StratifiedSampler(layers, weights, 2, 64, alpha=0.25)
        rows = sampler.draw(torch.Generator().manual_seed(17))
        self.assertNotIn(4, rows.tolist())
        for layer in (0, 1):
            torch.testing.assert_close(sampler.weight[layers[rows] == layer].sum(), weights[layers == layer].sum())
        self.assertGreater(int((layers[rows] == 1).sum()), 64 * 0.06)
        self.assertGreaterEqual(float(sampler.weight.square().sum().reciprocal()), 0.7 * 64)

    def test_regional_loss_keeps_mass_difference_and_gate_gradient(self):
        x = torch.tensor([[0.2], [0.8]], dtype=torch.float64, requires_grad=True)
        y = x.detach()
        type_probs = torch.ones((2, 1), dtype=x.dtype)
        wx, wy = x.new_tensor([0.5, 0.5]), x.new_tensor([0.2, 0.8])
        gates = lambda z: (-(z - 1).square()).exp()
        mmd, mass_delta = region_discrepancies(x, wx, type_probs, gates(x),
                                              y, wy, type_probs, gates(y), (1.0,))
        self.assertGreater(float(mmd.detach()), 0)
        self.assertLess(float(mass_delta.detach()), 0)
        gate_gradient, = torch.autograd.grad(mass_delta.sum(), x)
        self.assertGreater(float(gate_gradient.norm()), 0)

    def test_local_fit_with_tail_and_region_round_trips(self):
        rng = torch.Generator().manual_seed(29)
        x, y = torch.randn((2, 128, 2), generator=rng, dtype=torch.float64)
        y = y + x.new_tensor([0.25, -0.1])
        snaps = tuple(Snapshot(z, (z[:, 0] > 0).long(), t, 'synthetic/local-test', ('A', 'B'))
                      for t, z in enumerate((x, y)))
        config = FitConfig(drift='local', anchor_count=16, tail_sampling_alpha=0.1, region_strength=2.0,
                           initialize_mean_displacement=True, anchor_smoothness=0.05, diffusion=0.01,
                           batch_size=24, readout_steps=3, warmup_steps=1, joint_steps=2, sinkhorn_iterations=3)
        model = fit(snaps, config)
        self.assertEqual(len(model.history['region_loss']), 2)
        self.assertTrue(torch.isfinite(model.motion.anchor_velocity()).all())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.pt'
            save_checkpoint(model, path)
            reloaded = load_checkpoint(path)
            torch.testing.assert_close(model.motion.anchors, reloaded.motion.anchors, atol=0, rtol=0)
            original, restored = (predict(m, snaps[1], [2, 4], seed=1) for m in (model, reloaded))
            for t in (2, 4):
                for key in ('z', 'weight', 'type_probs'):
                    torch.testing.assert_close(getattr(original[t], key), getattr(restored[t], key), atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
