"""Regression tests for raw / working coordinates and the two 30-D losses."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from embryo_dynamics.contracts import ParticleState, Snapshot
from embryo_dynamics.drift.extrapolation import LocalOT
from embryo_dynamics.drift.ot_gmr import calibrate_gmr_displacement
from embryo_dynamics.growth.estimate import GrowthEstimator, GrowthFitConfig, growth_endpoint_target, joint_features
from embryo_dynamics.growth.joint import fit_joint_growth
from embryo_dynamics.losses import _rbf, sinkhorn_divergence
from embryo_dynamics.predict import predict
from embryo_dynamics.train import FitConfig, _weighted_spread, fit, load_checkpoint, save_checkpoint


class ScalingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rng = torch.Generator().manual_seed(415)
        self.cfg = FitConfig(drift='gmr_affine', batch_size=16, seed=2, diffusion=.005, max_step=.5,
                             readout_steps=2, warmup_steps=1, joint_steps=2, sinkhorn_iterations=4,
                             normalize_sinkhorn_by_dim=True, kernel_scale_mode='radius')
        data = []
        for t, n in enumerate((31, 47)):
            z = torch.randn(n, 30, dtype=torch.float64, generator=self.rng)
            z = z * torch.linspace(.4, 6, 30) + t * 5 + 13
            mass = torch.arange(1, n + 1).to(z)
            data.append(Snapshot(z, torch.arange(n) % 2, t, 'highdim', ('a', 'b'), mass))
        self.snapshots = tuple(data)

    def test_scaling_matches_manual_working_fit_and_roundtrip(self):
        raw = torch.cat([s.z for s in self.snapshots])
        w = torch.cat([s.sample_weight/s.sample_weight.sum()/2 for s in self.snapshots])
        mu = w @ raw
        variance = w @ (raw - mu).square()
        for mode in ('isotropic', 'zscore'):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                s = variance.sqrt() if mode == 'zscore' else variance.mean().sqrt().expand_as(mu)
                working = tuple(replace(p, z=(p.z - mu) / s) for p in self.snapshots)
                scaled = fit(self.snapshots, replace(self.cfg, latent_scale_mode=mode))
                manual = fit(working, self.cfg)
                torch.testing.assert_close(scaled.latent_mean, mu)
                torch.testing.assert_close(scaled.latent_scale, s)
                for key in ('objective', 'joint_mmd_squared'):
                    torch.testing.assert_close(torch.tensor(scaled.history[key]), torch.tensor(manual.history[key]))
                path = Path(tmp) / 'model.pt'
                save_checkpoint(scaled, path)
                self.assertEqual(torch.load(path, weights_only=True)['format'], 6)
                loaded = load_checkpoint(path)
                reference = predict(manual, working[0], [.5, 1], seed=2, n_particles=23)
                actual = predict(loaded, self.snapshots[0], [.5, 1], seed=2, n_particles=23)
                before = predict(scaled, self.snapshots[0], [.5, 1], seed=2, n_particles=23)
                for t in reference:
                    torch.testing.assert_close(actual[t].z, reference[t].z * s + mu)
                    torch.testing.assert_close(actual[t].type_probs, reference[t].type_probs)
                    torch.testing.assert_close(actual[t].z, before[t].z, atol=0, rtol=0)

    def test_growth_frozen_and_joint_fit_match_manual_coordinates(self):
        cfg = GrowthFitConfig('type_linear', steps=3, learning_rate=.02)
        for mode in ('zscore', 'isotropic'):
            scaled = fit(self.snapshots, replace(self.cfg, latent_scale_mode=mode))
            working = tuple(replace(s, z=scaled.to_work(s.z)) for s in self.snapshots)
            manual = replace(scaled, config=self.cfg, latent_mean=None, latent_scale=None)
            e = GrowthEstimator(scaled, self.snapshots, seed=13)
            m = GrowthEstimator(manual, working, seed=13)
            torch.testing.assert_close(e.bank.left_z, m.bank.left_z)
            torch.testing.assert_close(e.target_joint, m.target_joint)
            fixed, manual_fixed = e.fit(cfg), m.fit(cfg)
            joint = fit_joint_growth(fixed, self.snapshots, cfg, seed=13)
            manual_joint = fit_joint_growth(manual_fixed, working, cfg, seed=13)
            for a, b in ((fixed, manual_fixed), (joint, manual_joint)):
                self.assertEqual(a.history, b.history)
                torch.testing.assert_close(a.latent_mean, scaled.latent_mean)
                torch.testing.assert_close(a.latent_scale, scaled.latent_scale)
                torch.testing.assert_close(a.growth_rate(self.snapshots[0].z), b.growth_rate(working[0].z))
                p, q = predict(a, self.snapshots[0], [1], seed=11)[1], predict(b, working[0], [1], seed=11)[1]
                torch.testing.assert_close(p.z, a.to_raw(q.z))
                torch.testing.assert_close(p.weight, q.weight)

    def test_radius_kernel_and_fourier_inner_product(self):
        z = torch.randn(256, 30, dtype=torch.float64, generator=self.rng)
        weight = z.new_full((len(z),), 1 / len(z))
        radius = _weighted_spread(z, weight, 'radius')
        self.assertAlmostEqual(radius, _weighted_spread(z, weight) * 30**.5)
        scales = (.5*radius, radius, 2*radius)
        k = _rbf(z, z, scales)
        self.assertTrue(.1 <= k[torch.triu_indices(256, 256, offset=1).unbind()].median() <= .7)
        snap = self.snapshots[0]
        mass = ParticleState.from_snapshot(snap).weight
        omega, phase, _, _ = growth_endpoint_target(snap, mass, scales, 16384, 19)
        q = torch.nn.functional.one_hot(snap.cell_type, 2).to(z)
        features = joint_features(snap.z, q, omega, phase)
        expected = _rbf(snap.z, snap.z, scales) * (q @ q.T)
        self.assertLess(float((features @ features.T - expected).abs().max()), .035)

    def test_normalization_preserves_raw_cost_iterations_and_gradients(self):
        for factor in (1, 150):  # include the log-domain fallback
            x = (self.snapshots[0].z[:14] * factor).requires_grad_()
            y = self.snapshots[1].z[:13] * factor
            logits = torch.linspace(-1, 1, len(x), dtype=x.dtype, requires_grad=True)
            wy = y.new_ones(len(y)) / len(y)
            options = dict(epsilon=6., iterations=12)
            def value(normalize):
                # Include one zero-mass source particle.
                w = torch.cat((logits[:1] * 0, logits[1:].softmax(dim=0)))
                return sinkhorn_divergence(x, w, y, wy, normalize_by_dim=normalize, **options)
            a, b = value(True), value(False) / x.shape[1]
            torch.testing.assert_close(a, b)
            for left, right in zip(torch.autograd.grad(a, (x, logits)), torch.autograd.grad(b, (x, logits))):
                torch.testing.assert_close(left, right, rtol=1e-8, atol=1e-9)

    def test_independent_mixture_cloud_floor_below_compressed_cloud(self):
        # Eight type centers in 30 dimensions; independent draws on both sides.
        centers = torch.randn(8, 30, generator=self.rng, dtype=torch.float64)
        z = centers[torch.arange(4096) % 8] + .2 * torch.randn(4096, 30, generator=self.rng, dtype=centers.dtype)
        z = (z - z.mean(0)) / z.var(0, unbiased=False).mean().sqrt()
        w = z.new_full((256,), 1 / 256)
        differences = []
        for _ in range(5):
            ix, iy = torch.randperm(len(z), generator=self.rng)[:512].split(256)
            def score(x):
                return sinkhorn_divergence(x, w, z[iy], w, epsilon=6., iterations=48, normalize_by_dim=True)
            differences.append(score(.7 * z[ix]) - score(z[ix]))
        self.assertGreater(torch.stack(differences).mean().item(), 0)

    def test_checkpoint_numpy_labels_and_final_window(self):
        import numpy as np
        model = fit(self.snapshots, self.cfg)
        labels = tuple(np.asarray(model.type_vocab))
        model = replace(model, type_vocab=labels, history={'objective': [99.] + list(range(50))})
        record = model.training_record()
        self.assertEqual(record['objective_last50_count'], 50)
        self.assertEqual(record['objective_last50_mean'], 24.5)
        self.assertEqual(record['objective_last50_slope'], 1.)
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'model.pt'
            save_checkpoint(model, p)
            self.assertEqual(load_checkpoint(p).type_vocab, ('a', 'b'))

    def test_ot_calibration_converts_positions_and_displacements(self):
        gmr = fit(self.snapshots, replace(self.cfg, latent_scale_mode='isotropic'))
        ot = LocalOT(30, 2, self.cfg.hidden_dim, size=6).double()
        ot.endpoints.copy_(self.snapshots[1].z[:6])
        ot.displacements.copy_(torch.randn(6, 30, dtype=torch.float64, generator=self.rng))
        ot.log_mass.fill_(-torch.log(torch.tensor(6.)).item())
        ot.bandwidth.fill_(10)
        raw = replace(gmr, motion=ot, config=replace(self.cfg, drift='local_ot'),
                      latent_scale=None, latent_mean=None)
        converted = deepcopy(ot)
        converted.endpoints.copy_(gmr.to_work(ot.endpoints))
        converted.displacements.div_(gmr.latent_scale)
        converted.bandwidth.div_(gmr.latent_scale[0])
        same_work = replace(gmr, motion=converted, config=replace(gmr.config, drift='local_ot'))
        a = calibrate_gmr_displacement(gmr, raw)
        b = calibrate_gmr_displacement(gmr, same_work)
        torch.testing.assert_close(a.motion.expert_bias, b.motion.expert_bias)
        torch.testing.assert_close(a.motion.expert_matrix, b.motion.expert_matrix)

    def test_bad_scaling_fields_rejected_and_flat_axis_floored(self):
        for key, value in [('latent_scale_mode', 'stagewise'), ('kernel_scale_mode', 'dimension'),
                           ('normalize_sinkhorn_by_dim', 1)]:
            with self.assertRaises(ValueError):
                replace(self.cfg, **{key: value})
        snapshots = []
        for snap in self.snapshots:
            z = snap.z.clone()
            z[:, 1] = 0
            snapshots.append(replace(snap, z=z))
        scaled = fit(snapshots, replace(self.cfg, latent_scale_mode='zscore'))
        self.assertEqual(scaled.latent_scale[1].item(), 1e-6)
        self.assertFalse(scaled.to_work(snapshots[0].z)[:, 1].any())
        with self.assertRaises(ValueError):
            replace(scaled, latent_scale=None)

    def test_old_formats_default_identity_and_format_five_growth(self):
        basic = fit(self.snapshots, replace(self.cfg, normalize_sinkhorn_by_dim=False, kernel_scale_mode='rms'))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'legacy.pt'
            save_checkpoint(basic, path)
            payload = torch.load(path, weights_only=True)
            for k in ('latent_scale_mode', 'kernel_scale_mode', 'normalize_sinkhorn_by_dim'):
                payload['config'].pop(k)
            for k in ('latent_mean', 'latent_scale'):
                payload.pop(k)
            for format_id in range(1, 6):
                torch.save(dict(payload, format=format_id), path)
                loaded = load_checkpoint(path)
                self.assertIsNone(loaded.latent_scale)
                a, b = [predict(m, self.snapshots[0], [1], seed=19)[1] for m in (basic, loaded)]
                torch.testing.assert_close(a.z, b.z, rtol=0, atol=0)
            growth = GrowthEstimator(basic, self.snapshots, seed=2).fit(GrowthFitConfig('type_constant', steps=1))
            newer = Path(tmp) / 'bounded.pt'
            save_checkpoint(growth, newer)
            bounded = torch.load(newer, weights_only=True)
            torch.save(dict(bounded, format=5, config=payload['config']), path)
            loaded = load_checkpoint(path)
            self.assertEqual(loaded.growth.name, 'type_constant')
            torch.testing.assert_close(loaded.growth_rate(self.snapshots[0].z), growth.growth_rate(self.snapshots[0].z))
