from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from embryo_dynamics.contracts import Snapshot, ParticleState
from embryo_dynamics.drift.type_dissipative import TypeDissipative
from embryo_dynamics.drift.unbalanced_ot import decay_rate, effective_time, product_sinkhorn
from embryo_dynamics.solver import simulate
from embryo_dynamics.drift.expression_mean import FrozenMeanChange
from embryo_dynamics.growth.estimate import type_rate_penalty, GrowthFitConfig
from embryo_dynamics.growth.estimate import joint_features
from embryo_dynamics.growth.joint import fit_joint_growth
from embryo_dynamics.growth.registry import BoundedGrowth
from embryo_dynamics.losses import joint_mmd_squared
from embryo_dynamics.predict import predict
from embryo_dynamics.train import fit, FitConfig, load_checkpoint, save_checkpoint
from encoder_decoder_v1 import EncoderDecoder


class DissipativeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        gen = torch.Generator().manual_seed(6)
        self.vocab = tuple(map(str, range(12)))
        self.ss = tuple(
            Snapshot(
                torch.randn(72, 3, dtype=torch.float64, generator=gen) + t,
                torch.arange(72) % n,
                t,
                'toy',
                self.vocab,
            )
            for t, n in ((0, 3), (1, 12))
        )
        self.cfg = FitConfig(
            drift='type_dissipative',
            latent_scale_mode='zscore',
            readout_steps=2,
            warmup_steps=1,
            joint_steps=1,
            hidden_dim=8,
            max_step=0.25,
        )

    def test_local_center_spectrum_proxies_and_gradients(self):
        fitted = fit(self.ss, self.cfg)
        m = fitted.motion
        a = m.matrix()
        self.assertLessEqual(float(torch.linalg.eigvalsh(0.5 * (a + a.T)).max()), -0.05 + 1.0e-11)
        q = torch.eye(12, dtype=a.dtype)
        torch.testing.assert_close(m(m.centers, q), m.velocity, rtol=0, atol=0)
        self.assertEqual(int(m.new_type.sum()), 9)
        v0, v1 = [fitted.to_work(s.z) for s in self.ss]
        raw_centers = torch.stack([self.ss[1].z[self.ss[1].cell_type == i].mean(0) for i in range(12)])
        nearest = torch.cdist(raw_centers[3:], raw_centers[:3]).argmin(1)
        np.testing.assert_array_equal(m.neighbor[3:], nearest)
        for j, k in enumerate(nearest, 3):
            torch.testing.assert_close(
                m.proxy[j],
                0.5 * (v1[self.ss[1].cell_type == k].mean(0) - v0[self.ss[0].cell_type == k].mean(0)),
            )
        m.velocity.requires_grad_(True)
        with torch.no_grad():
            m.velocity[m.new_type] = m.proxy[m.new_type] + 0.1
        grad = torch.autograd.grad(m.proxy_penalty(), m.velocity)[0]
        self.assertTrue((grad[m.new_type] > 0).all() and (grad[~m.new_type] == 0).all())
        field = BoundedGrowth('type_constant', 0.5, a.new_zeros(3), a.new_ones(3), 12)
        field.mix_bounded_rates = True
        with torch.no_grad():
            field.score.type_scores.fill_(0.2)
        gc = GrowthFitConfig('type_constant', type_penalty_weights=(1.0,) * 3 + (5.0,) * 9)
        grad = torch.autograd.grad(type_rate_penalty(field, gc), field.score.type_scores)[0]
        torch.testing.assert_close(grad[3:], (5 * grad[0]).expand(9))
        # Nonlinear clipping happens per type before mixing its rate.
        with torch.no_grad():
            field.score.type_scores[0] = -0.9
        soft = q.new_full((1, 12), 1 / 12)
        torch.testing.assert_close(
            field(a.new_zeros(1, 3), soft), soft @ (0.5 * (field.score.type_scores / 0.5).tanh())
        )

    def test_source_type_only_first_day_and_checkpoint(self):
        m = fit(self.ss, replace(self.cfg, source_type_first_day=True))
        s = self.ss[1]
        pred = predict(m, s, [4], seed=5)[4]
        mid = predict(m, s, [2], seed=5)[2]
        later = predict(m, replace(s, z=mid.z, time=2), [4], seed=5, source_type_first_day=False)[4]
        torch.testing.assert_close(pred.z, later.z)
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'm.pt'
            save_checkpoint(m, p)
            self.assertEqual(torch.load(p, weights_only=True)['format'], 6)
            after = predict(load_checkpoint(p), s, [4], seed=5)[4]
            torch.testing.assert_close(pred.z, after.z, atol=0, rtol=0)

    def test_optional_frozen_decoder_train_mean_loss(self):
        enc = EncoderDecoder.load()
        target = FrozenMeanChange(enc, np.zeros(len(enc.output_genes)), 48)
        z = torch.randn(
            5, 30, dtype=torch.float64, generator=torch.Generator().manual_seed(2), requires_grad=True
        )
        cols = target.genes[:48]
        predicted = target.decode(z, cols)
        np.testing.assert_allclose(
            predicted.detach(), enc.decode(z.detach().numpy())[:, cols], atol=2.0e-6, rtol=2.0e-5
        )
        w = z.new_full((5,), 0.2)
        loss = target(z.detach() * 0.5, z, w, w, 0)
        self.assertGreater(float(torch.autograd.grad(loss, z)[0].norm()), 0)

    def test_training_source_labels_follow_sampled_particles_and_endpoint_stays_soft(self):
        cfg = replace(self.cfg, latent_scale_mode='none', source_type_first_day=True,
                      train_with_source_type=True, balance_types=True)
        source = self.ss[0]
        steps = round(1 / cfg.max_step)
        forward = TypeDissipative.forward
        drift_calls = []
        def checked_drift(motion, z, q=None):
            if len(drift_calls) % steps == 0:
                # Identify sampled particles from their initial positions, including repeated rows.
                idx = torch.cdist(z, source.z).argmin(1)
                expected = torch.nn.functional.one_hot(source.cell_type[idx], len(self.vocab)).to(z)
            else:
                expected = drift_calls[-1]
            self.assertTrue(torch.equal(q, expected))
            drift_calls.append(expected)
            return forward(motion, z, q)

        with patch.object(TypeDissipative, 'forward', checked_drift), patch(
                'embryo_dynamics.train.joint_mmd_squared', wraps=joint_mmd_squared) as endpoint:
            zero = fit(self.ss, cfg)
        self.assertEqual(len(drift_calls), steps * (cfg.warmup_steps + cfg.joint_steps))
        z, _, q = endpoint.call_args.args[:3]
        torch.testing.assert_close(q, zero.motion.type_probs(z))
        self.assertTrue(((q > 0) & (q < 1)).all())

        expected = torch.nn.functional.one_hot(source.cell_type, len(self.vocab)).to(source.z)
        growth_forward = BoundedGrowth.forward
        def checked_growth(field, z, q):
            self.assertTrue(torch.equal(q, expected))
            return growth_forward(field, z, q)
        drift_calls.clear()
        with patch.object(TypeDissipative, 'forward', checked_drift), patch.object(
                BoundedGrowth, 'forward', checked_growth), patch(
                'embryo_dynamics.growth.joint.joint_features', wraps=joint_features) as endpoint:
            grown = fit_joint_growth(zero, self.ss, GrowthFitConfig('type_constant', steps=1),
                                     seed=17, feature_count=4)
        self.assertEqual(len(drift_calls), 2 * steps)
        z, q = endpoint.call_args.args[:2]
        torch.testing.assert_close(q, grown.motion.type_probs(z))
        self.assertTrue(((q > 0) & (q < 1)).all())

    def damped_model(self):
        model = fit(self.ss, replace(self.cfg, source_type_first_day=True, diffusion=.005))
        z = self.ss[1].z
        growth = BoundedGrowth('type_constant', .5, z.new_zeros(3), z.new_ones(3), len(self.vocab))
        growth.mix_bounded_rates = True
        with torch.no_grad():
            growth.score.type_scores.copy_(torch.linspace(-.4, .4, len(self.vocab)))
        return replace(model, growth=growth)

    def test_uot_velocity_initialization_and_missing_prototypes(self):
        x = torch.tensor([[0.], [6.], [8.]], dtype=torch.float64)
        y = torch.tensor([[1.], [8.], [10.]], dtype=x.dtype)
        k0, k1 = torch.tensor([0, 1, 1]), torch.tensor([0, 2, 2])
        a, b = x.new_tensor([.4, .4, .2]), x.new_tensor([.2, .5, .3])
        model = TypeDissipative(1, 3, 4, .05, proxy_mode='uot_progenitor', uot_epsilon=4.,
                                uot_tau=2., uot_eta_new=.4).double()
        model.fit_types(x, y, a, b, k0, k1, None)
        _, _, p, q, _ = product_sinkhorn(torch.cdist(x, y).square(), a, b, 4., 2.)
        arrive = y.numpy() - q.T @ x.numpy()
        depart = p @ y.numpy() - x.numpy()
        want = np.array([1., np.average(depart[1:, 0], weights=a[1:]),
                         .4 * np.average(arrive[1:, 0], weights=b[1:])])
        np.testing.assert_allclose(model.velocity.detach()[:, 0], want)
        self.assertEqual(model.neighbor[2], 1)
        self.assertEqual(model.proxy[2], model.velocity[2])
        self.assertEqual(model.new_type.tolist(), [False, False, True])
        with patch('embryo_dynamics.drift.type_dissipative.prototypes',
                   side_effect=[(x[:1], a.new_ones(1), k0[:1]), (y[:1], b.new_ones(1), k1[:1])]):
            model.fit_types(x, y, a, b, k0, k1, None)
        np.testing.assert_array_equal(model.velocity.detach()[:, 0], [1., 0., .5])
        self.assertEqual(model.neighbor[2], 0)
        self.assertEqual(model.proxy[2], model.velocity[2])

    def manual_prediction(self, model, boundary, end):
        source = self.ss[1]
        initial = ParticleState.from_snapshot(source)
        initial = replace(initial, z=model.to_work(initial.z))
        q = torch.nn.functional.one_hot(source.cell_type, len(self.vocab)).to(source.z)
        opts = dict(max_step=model.config.max_step, diffusion=model.config.diffusion,
                    generator=torch.Generator().manual_seed(7))
        state = simulate(initial, [boundary], lambda u: model.motion(u, q),
                         growth_rate=lambda u: model.working_growth_rate(u, q), **opts)[boundary]
        if end > boundary:
            state = simulate(state, [end], model.motion, growth_rate=model.working_growth_rate, **opts)[end]
        return model.to_raw(state.z), state.weight

    def test_alpha_one_bitwise(self):
        model = self.damped_model()
        args = model, self.ss[1], [2, 4]
        old, new = predict(*args, seed=7), predict(*args, seed=7, extrapolate_alpha=1.)
        for t in (2, 4):
            for name in ('z', 'weight', 'type_probs'):
                self.assertTrue(torch.equal(getattr(old[t], name), getattr(new[t], name)))

    def test_alpha_first_day_matches_manual(self):
        model = self.damped_model()
        pred = predict(model, self.ss[1], [2], seed=7, extrapolate_alpha=.75)[2]
        z, w = self.manual_prediction(model, 1.75, 1.75)
        self.assertEqual(pred.time, 2)
        self.assertTrue(torch.equal(pred.z, z) and torch.equal(pred.weight, w))

    def test_alpha_rejects_early_start_and_invalid_values(self):
        model = self.damped_model()
        with self.assertRaises(ValueError):
            predict(model, self.ss[0], [1], seed=7, extrapolate_alpha=.75)
        for alpha in (0, -1, 1.01, np.inf, np.nan):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                predict(model, self.ss[1], [2], seed=7, extrapolate_alpha=alpha)

    def test_alpha_three_days_switches_at_damped_boundary(self):
        model = self.damped_model()
        pred = predict(model, self.ss[1], [4], seed=7, extrapolate_alpha=.75)[4]
        end = 1 + effective_time(3., decay_rate(.75))
        z, w = self.manual_prediction(model, 1.75, end)
        z_wrong, w_wrong = self.manual_prediction(model, 2., end)
        self.assertEqual(pred.time, 4)
        self.assertTrue(torch.equal(pred.z, z) and torch.equal(pred.weight, w))
        self.assertFalse(torch.allclose(pred.z, z_wrong) or torch.allclose(pred.weight, w_wrong))
