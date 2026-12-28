from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np
import torch

from embryo_dynamics.contracts import Snapshot
from embryo_dynamics.drift.unbalanced_ot import product_sinkhorn, decay_rate, effective_time, prototypes
from embryo_dynamics.predict import predict
from embryo_dynamics.train import FitConfig, fit, save_checkpoint, load_checkpoint


class PrototypeTests(unittest.TestCase):
    def test_balanced_reference_and_growth_limit(self):
        cost = np.array([[0.0, 6.0, 2.0], [2.0, 1.0, 4.0]])
        a = np.array([0.32, 0.68])
        b = np.array([0.2, 0.3, 0.5])
        f, g, p, q, _ = product_sinkhorn(cost, a, b, 2.0, np.inf, tolerance=1.0e-11)
        kernel = np.exp(-cost / 2)
        v = np.ones(3)
        for _ in range(500):
            u = a / (kernel @ v)
            v = b / (kernel.T @ u)
        plan = u[:, None] * kernel * v
        np.testing.assert_allclose(a[:, None] * p, plan, atol=1.0e-8)
        np.testing.assert_allclose(b * q, plan, atol=1.0e-8)
        np.testing.assert_allclose(p @ np.arange(3), plan @ np.arange(3) / a, atol=1.0e-8)
        np.testing.assert_array_equal((g - q.T @ f) / np.inf, 0)

    def test_type_floor_and_remaining_mass_proportions(self):
        points = torch.arange(100, dtype=torch.float64)[:, None]
        labels = torch.tensor([0] * 90 + [1] * 10)
        _, mass, k, assignment = prototypes(
            points, torch.ones(100) / 100, labels, 16, 17, return_assignment=True
        )
        np.testing.assert_array_equal(torch.bincount(k), [11, 5])
        np.testing.assert_array_equal(k[assignment], labels)
        self.assertAlmostEqual(float(mass[k == 0].sum()), 0.9, places=6)

    def test_isolated_growth_and_uneven_refinement(self):
        rng = np.random.default_rng(42)
        for n in (1, 50):
            groups = np.repeat([0, 1], n)

            def masses(totals):
                parts = []
                for total in totals:
                    x = rng.uniform(0.05, 1, n)
                    parts.extend(total * x / x.sum())
                return np.array(parts)

            a, b = masses([0.6, 0.4]), masses([0.4, 0.6])
            f, g, p, q, _ = product_sinkhorn((groups[:, None] - groups) ** 2 * 1.0e5, a, b, 6.0, 5.0, 1.0e-10)
            target = np.log([2 / 3, 3 / 2])[groups]
            np.testing.assert_allclose((g - q.T @ f) / 5, target, atol=1.0e-6)
            np.testing.assert_allclose((p @ g - f) / 5, target, atol=1.0e-6)
            np.testing.assert_allclose(p.sum(1), 1)
            np.testing.assert_allclose(q.sum(0), 1)

    def test_decay_exact_and_safe_linear_limit(self):
        gamma = decay_rate(0.75)
        self.assertAlmostEqual(effective_time(1, gamma), 0.75, places=12)
        self.assertAlmostEqual(gamma, 0.60586, places=4)
        self.assertAlmostEqual(effective_time(3, gamma), 1.3825, places=3)
        self.assertEqual(effective_time(3, decay_rate(1.0)), 3.0)

    def test_growth_uses_same_damped_time_and_new_type_attenuation(self):
        x = torch.tensor([[0.0], [1.0], [20.0], [21.0]], dtype=torch.float64)
        labels = torch.tensor([0, 0, 1, 1])
        vocab = ('shared', 'vanished', 'new')
        s0 = Snapshot(x, labels, 0, 'toy', vocab)
        s1 = Snapshot(x + 2, torch.tensor([0, 0, 2, 2]), 1, 'toy', vocab)
        model = fit((s0, s1), FitConfig(drift='prototype_uot', readout_steps=1, uot_growth=True))
        motion = model.motion
        d = motion.centers1 - motion.p_backward.T @ motion.centers0
        d[motion.labels1 == 2] *= 0.25
        torch.testing.assert_close(d, motion.displacement1)
        torch.testing.assert_close(motion.displacement0, motion.p_forward @ motion.centers1 - motion.centers0)
        v, r = motion.fields(s1.z)
        self.assertTrue((r.abs() <= 0.4).all())
        self.assertTrue((v.norm(dim=1) <= motion.limit + 1.0e-10).all())
        pred = predict(model, s1, [2, 4], seed=7)
        for t in (2, 4):
            h = effective_time(t - 1, motion.gamma)
            torch.testing.assert_close(pred[t].z, s1.z + h * v)
            torch.testing.assert_close(pred[t].weight, (h * r).softmax(0))
        v, r = motion.fields(s0.z, forward=True)
        early = predict(model, s0, [1], seed=11, mode='e85_to_e95_eval')[1]
        torch.testing.assert_close(early.z, s0.z + v)
        torch.testing.assert_close(early.weight, r.softmax(0))
        with self.assertRaises(ValueError):
            predict(model, s0, [1], seed=11)

    def test_30d_budget_roundtrip_and_closed_form_zero(self):
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(7)
        vocab = tuple(str(k) for k in range(26))
        snaps = tuple(
            Snapshot(
                torch.randn(n, 30, generator=rng, dtype=torch.float64) + t * 0.1,
                torch.arange(n) % 26,
                t,
                'toy',
                vocab,
            )
            for n, t in ((13433, 0), (13647, 1))
        )
        start = time.monotonic()
        model = fit(snaps, FitConfig(drift='prototype_uot', readout_steps=1, latent_scale_mode='isotropic'))
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 15.0)
        for t in (0, 1):
            m = getattr(model.motion, f'mass{t}')
            self.assertEqual(len(m), 512)
            self.assertAlmostEqual(float(m.sum()), 1.0)
        s = Snapshot(snaps[1].z[:27], snaps[1].cell_type[:27], 1, 'toy', vocab)
        ans = predict(model, s, [2, 4], seed=9)
        np.testing.assert_array_equal(ans[4].weight.numpy(), np.full(27, 1 / 27))
        torch.testing.assert_close(
            (ans[4].z - s.z) / (ans[2].z - s.z),
            torch.full_like(s.z, effective_time(3, decay_rate(0.75)) / 0.75),
            atol=1.0e-7,
            rtol=1.0e-7,
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.pt'
            save_checkpoint(model, path)
            after = predict(load_checkpoint(path), s, [2, 4], seed=2)
            torch.testing.assert_close(after[4].z, ans[4].z, rtol=0, atol=0)
