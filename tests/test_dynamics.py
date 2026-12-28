"""v0.1.0 数值内核、边界检查和调用契约。"""

from math import log
import unittest

import torch

from embryo_dynamics.contracts import ParticleState, Prediction, Snapshot
from embryo_dynamics.evaluate import type_mass
from embryo_dynamics.predict import copy_last
from embryo_dynamics.solver import simulate


class DynamicsTests(unittest.TestCase):
    def setUp(self):
        self.z = torch.tensor([[1.0], [3.0]], dtype=torch.float64)
        self.labels = torch.tensor([0, 1])
        self.snapshot = Snapshot(self.z, self.labels, 0.0, "fixture", ("a", "b"))
        self.initial = ParticleState.from_snapshot(self.snapshot)

    def test_growth_uses_pre_step_position(self):
        drift = lambda z: z
        growth = lambda z: z[:, 0]
        states = simulate(self.initial, [1.0], drift, growth_rate=growth, max_step=0.5)
        state = states[1.0]
        torch.testing.assert_close(state.z, 2.25 * self.z)
        # 两步起点的速率差分别为 2 和 3，积分后的对数质量比为 2.5。
        self.assertAlmostEqual(float(state.log_weight[1] - state.log_weight[0]), 2.5)

    def test_diffusion_matches_prescribed_increments_and_lands_on_targets(self):
        # 第一个区间有两步 0.25，第二个区间有一步 0.125。
        noise = self.z.new_ones((3, 2, 1))
        states = simulate(self.initial, [0.5, 0.625], torch.zeros_like, diffusion=0.5,
                          max_step=0.25, standard_noise=noise)
        torch.testing.assert_close(states[0.5].z, self.z + 1)
        torch.testing.assert_close(states[0.625].z, self.z + 1 + 0.125 ** 0.5)

    def test_finite_step_preserves_float32_and_generator_reproducibility(self):
        initial = ParticleState(self.z.float(), self.initial.log_weight.float(), 0.0)
        results = [simulate(initial, [1.0], torch.zeros_like, diffusion=0.2,
                            generator=torch.Generator().manual_seed(8))[1.0] for _ in range(2)]
        self.assertEqual(results[0].z.dtype, torch.float32)
        torch.testing.assert_close(results[0].z, results[1].z, rtol=0, atol=0)

    def test_gradients_pass_through_drift_and_normalized_growth(self):
        drift = self.z.new_tensor(0.1, requires_grad=True)
        growth = self.z.new_tensor(0.2, requires_grad=True)
        state = simulate(self.initial, [1.0], lambda z: drift.expand_as(z),
                         growth_rate=lambda z: growth * self.labels, max_step=0.25)[1.0]
        (state.weight @ state.z[:, 0]).backward()
        self.assertAlmostEqual(float(drift.grad), 1.0)
        positive_mass = 1 / (1 + torch.exp(-growth.detach()))
        self.assertAlmostEqual(float(growth.grad), float(2 * positive_mass * (1 - positive_mass)))

    def test_zero_source_mass_stays_zero_without_damaging_branch_state(self):
        initial = ParticleState(self.z, self.z.new_tensor([float('-inf'), 5]), 0.0, self.labels)
        state = simulate(initial, [2.0], torch.zeros_like,
                         growth_rate=lambda z: z.new_tensor([log(2), 0.0]))[2.0]
        torch.testing.assert_close(state.weight, self.z.new_tensor([0, 1]))
        self.assertIs(state.branch, initial.branch)

    def test_copy_last_keeps_weights_and_type_order(self):
        weighted = Snapshot(self.z, self.labels, 1.0, "fixed", ("A", "B"), self.z.new_tensor([2, 6]))
        forecasts = copy_last(weighted, [2.0, 4.0])
        for time, forecast in forecasts.items():
            with self.subTest(time=time):
                torch.testing.assert_close(forecast.z, weighted.z)
                torch.testing.assert_close(type_mass(forecast), self.z.new_tensor([0.25, 0.75]))
                self.assertAlmostEqual(forecast.diagnostics['ess'], 1.6)
                self.assertEqual(forecast.time, time)
                self.assertEqual(forecast.representation_id, "fixed")
                self.assertEqual(forecast.type_vocab, ("A", "B"))

    def test_contracts_reject_invalid_values(self):
        with self.assertRaisesRegex(ValueError, "sample_weight"):
            Snapshot(self.z, self.labels, 0.0, "fixed", ("A", "B"), self.z.new_zeros(2))
        with self.assertRaisesRegex(ValueError, "索引范围"):
            Snapshot(self.z, self.labels, 0.0, "fixed", ("A",))
        with self.assertRaisesRegex(ValueError, "每行和"):
            Prediction(self.z, self.initial.weight, self.z.new_ones((2, 2)), 1.0, "fixed", ("A", "B"))

    def test_solver_rejects_unsorted_targets_and_missing_noise_stream(self):
        with self.assertRaisesRegex(ValueError, "严格递增"):
            simulate(self.initial, [2.0, 1.0], torch.zeros_like)
        with self.assertRaisesRegex(ValueError, "generator"):
            simulate(self.initial, [1.0], torch.zeros_like, diffusion=0.5)


if __name__ == "__main__":
    unittest.main()
