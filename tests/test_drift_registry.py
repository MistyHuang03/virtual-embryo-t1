"""覆盖 30 维候选的公共入口、checkpoint 和 t=2 双路径。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from embryo_dynamics.contracts import Snapshot
from embryo_dynamics.drift.diagnostics import gate_diagnostics
from embryo_dynamics.drift.gmr_affine import GMRAffine, GMRDissipative, VARIANCE_FLOOR
from embryo_dynamics.drift.leaky_sigmoid_field import LeakySigmoidField, INITIAL_LEAK
from embryo_dynamics.drift.registry import DRIFT_REGISTRY
from embryo_dynamics.predict import predict
from embryo_dynamics.selection import validate_drift
from embryo_dynamics.train import FitConfig, fit, load_checkpoint, save_checkpoint


class DriftRegistryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(5)
        self.snapshots = tuple(
            Snapshot(torch.randn((72, 30), dtype=torch.float64, generator=rng) + .1 * t,
                     torch.arange(72) % 3, float(t), 'test-30d', ('A', 'B', 'C')) for t in range(3)
        )
        self.directions = F.normalize(torch.randn((8, 30), dtype=torch.float64, generator=rng), dim=1)
        self.options = dict(hidden_dim=64, batch_size=12, readout_steps=2, warmup_steps=1, joint_steps=2,
                            max_step=.5, sinkhorn_iterations=3, anchor_count=64,
                            initialize_mean_displacement=True)

    def test_registry_trains_and_round_trips_30d(self):
        counts = {'affine': 930, 'mlp': 9216, 'bounded_local': 1920,
                  'gmr_affine': 3964, 'gmr_dissipative': 7564, 'leaky_sigmoid_field': 3905,
                  'translation': 0, 'local_ot': 0, 'type_dissipative': 1890, 'prototype_uot': 0}
        self.assertEqual(tuple(DRIFT_REGISTRY), tuple(counts))
        readout = None
        with TemporaryDirectory() as tmp:
            for drift, count in counts.items():
                with self.subTest(drift=drift):
                    config = FitConfig(drift=drift, mlp_activation='tanh' if drift == 'mlp' else 'silu',
                                       sinkhorn_epsilon=8. if drift == 'local_ot' else .16, **self.options)
                    model = fit(self.snapshots[:2], config)
                    velocity_count = sum(p.numel() for n, p in model.motion.named_parameters()
                                         if not n.startswith('type_readout.'))
                    self.assertEqual(velocity_count, count)
                    self.assertEqual(model.motion(self.snapshots[0].z).shape, (72, 30))
                    predicted = predict(model, self.snapshots[1], (2,), seed=11)[2]
                    state = model.motion.type_readout.state_dict()
                    if readout is None:
                        readout = state
                    else:
                        for key, value in state.items():
                            torch.testing.assert_close(value, readout[key], atol=0, rtol=0)
                    path = Path(tmp) / f'{drift}.pt'
                    save_checkpoint(model, path)
                    restored = load_checkpoint(path)
                    self.assertEqual(restored.config, config)
                    actual = predict(restored, self.snapshots[1], (2,), seed=11)[2]
                    for key in ('z', 'weight', 'type_probs'):
                        torch.testing.assert_close(getattr(actual, key), getattr(predicted, key), atol=0, rtol=0)

    def test_gmr_retains_affine_slope_and_handles_degenerate_training(self):
        model = GMRAffine(2, 3, 8).double()
        z = torch.zeros((6, 2), dtype=torch.float64)
        with torch.no_grad():
            model.initialize(z, z.new_full((len(z),), 1 / len(z)), None)
            matrix = z.new_tensor([[0.3, -0.5], [0.2, 0.4]])
            model.expert_matrix.copy_(matrix.expand_as(model.expert_matrix))
        self.assertTrue((model.variance() > VARIANCE_FLOOR).all())
        point = z.new_tensor([[7.0, -3.0]]).requires_grad_()
        gates = model.gate_weights(point)
        torch.testing.assert_close(gates.sum(dim=1), point.new_ones(1))
        torch.testing.assert_close(model(point), point @ matrix.T)
        torch.testing.assert_close(torch.autograd.functional.jacobian(model, point)[0, :, 0, :], matrix)

    def test_leaky_field_matches_formula_with_positive_leak_and_gradients(self):
        model = LeakySigmoidField(2, 3, 8).double()
        self.assertIsNone(model.output.bias)
        self.assertAlmostEqual(float(model.leak()), INITIAL_LEAK)
        points = torch.tensor([[1.0, -2.0], [3.0, 4.0]], dtype=torch.float64, requires_grad=True)
        with torch.no_grad():
            model.output.weight.fill_(0.2)
        expected = model.input(points).sigmoid() @ model.output.weight.T - model.leak() * points
        torch.testing.assert_close(model(points), expected)
        model(points).square().sum().backward()
        for parameter in (model.raw_leak, model.input.weight, model.output.weight):
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(float(parameter.grad.norm()), 0.0)

    def test_dissipative_experts_and_mixed_radial_bound_after_training(self):
        cfg = FitConfig(drift='gmr_dissipative', gmr_kappa=.2, shape_strength=.5, **self.options)
        fitted = fit(self.snapshots[:2], cfg)
        model = fitted.motion
        self.assertIsInstance(model, GMRDissipative)
        self.assertEqual(len(fitted.history['conditional_mmd_squared']), 3)
        self.assertTrue(torch.isfinite(torch.tensor(fitted.history['conditional_mmd_squared'])).all())
        self.assertGreater(float(model.rotation.norm()), 0)
        matrices = model.expert_matrices()
        symmetric = (matrices + matrices.mT) / 2
        self.assertTrue((torch.linalg.eigvalsh(symmetric) <= -.2 + 1e-12).all())
        z = self.snapshots[2].z * 100
        radius = z.norm(dim=1)
        radial = (model(z) * z).sum(1)
        self.assertTrue((radial <= -cfg.gmr_kappa * radius.square() + model.expert_bias.norm(dim=1).max() * radius).all())

    def test_local_gate_stays_finite_and_velocity_is_bounded(self):
        model = fit(self.snapshots[:2], FitConfig(drift='bounded_local', **self.options)).motion
        z = self.snapshots[2].z * 10000
        rows = gate_diagnostics(model, z)
        gate = model.gate_weights(z)
        torch.testing.assert_close(gate.sum(1), torch.ones_like(z[:, 0]))
        self.assertTrue(all(values.isfinite().all() for values in rows.values()))
        self.assertTrue((rows['effective_centers'] >= 1 - 1e-12).all())
        self.assertTrue((rows['effective_centers'] <= len(model.anchors) + 1e-12).all())
        self.assertTrue((model(z).norm(dim=1) <= model.speed_limit).all())
        self.assertFalse(model.anchors.requires_grad)

    def test_validation_uses_observed_restart_and_never_refits(self):
        model = fit(self.snapshots[:2], FitConfig(drift='affine', **self.options))
        before = {name: x.clone() for name, x in model.motion.state_dict().items()}
        with patch('embryo_dynamics.selection.predict', wraps=predict) as predict_calls:
            result = validate_drift(model, *self.snapshots, self.directions, seed=10)
        first, second = predict_calls.call_args_list
        self.assertIs(first.args[1], self.snapshots[1])
        self.assertEqual(first.args[2], (2,))
        self.assertIs(second.args[1], self.snapshots[0])
        self.assertEqual(second.args[2], (1, 2))
        self.assertGreaterEqual(result['score'], 0)
        for name, x in model.motion.state_dict().items():
            torch.testing.assert_close(x, before[name], atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, '双路径选型'):
            validate_drift(model, self.snapshots[0], self.snapshots[1], self.snapshots[1], self.directions, seed=10)
