"""核对端点经验质量、冻结位移语义。"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from embryo_dynamics.contracts import ParticleState, Snapshot
from embryo_dynamics.drift.ot_gmr import calibrate_gmr_displacement
from embryo_dynamics.predict import predict
from embryo_dynamics.train import FitConfig, fit, initialize_dynamics, load_checkpoint, save_checkpoint


class ExtrapolationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = torch.tensor([[-1., 0.], [0., .1], [1., -.2], [45., 70.]], dtype=torch.float64)
        self.w = self.x.new_tensor([.2, .55, .25, 0.])
        self.source = Snapshot(self.x, torch.tensor([0, 1, 1, 0]), 0., 'example', ('A', 'B'), self.w)
        self.end = replace(self.source, time=1., z=1.25 * self.x + .5)
        self.cfg = FitConfig(readout_steps=2, max_step=.25, sinkhorn_epsilon=.8, bandwidth_multiple=.4)

    def test_weighted_translation_and_frozen_local_displacement(self):
        for name in ('translation', 'local_ot'):
            fitted = fit((self.source, self.end), replace(self.cfg, drift=name))
            motion = fitted.motion
            w = ParticleState.from_snapshot(self.end).weight
            delta = w @ self.end.z - self.w @ self.source.z
            if name == 'translation':
                torch.testing.assert_close(motion(self.x), delta.expand_as(self.x))
            else:
                self.assertEqual(len(motion.endpoints), 3)
                self.assertLess(float(motion.marginal_error), 1e-5)
                torch.testing.assert_close(motion.log_mass.exp() @ motion.displacements, delta,
                                           atol=3e-5, rtol=0)
                self.assertGreater(float(motion(self.end.z)[:3].std(0).max()), .01)
            future = predict(fitted, self.end, (2., 4.), seed=11)
            for time, prediction in future.items():
                torch.testing.assert_close(prediction.z, self.end.z + (time - 1) * motion(self.end.z))
                torch.testing.assert_close(w, prediction.weight)
            torch.testing.assert_close(future[4].z, predict(fitted, self.end, (4,), seed=11)[4].z)


    def test_ot_projection_and_checkpoint_rollout(self):
        snapshots = (self.source, self.end)
        gmr = initialize_dynamics(snapshots, replace(self.cfg, drift='gmr_affine'))
        ot = fit(snapshots, replace(self.cfg, drift='local_ot'))
        y = self.end.z[:3]
        initial = gmr.motion(y).clone()
        full = calibrate_gmr_displacement(gmr, ot, strength=1)
        half = calibrate_gmr_displacement(gmr, ot, strength=.5)
        unchanged = calibrate_gmr_displacement(gmr, strength=0)
        fresh = calibrate_gmr_displacement(gmr, ot, strength=1, freeze_velocity=False)
        torch.testing.assert_close(full.motion.gate_weights(y), gmr.motion.gate_weights(y), atol=0, rtol=0)
        torch.testing.assert_close(initial, unchanged.motion(y), atol=0, rtol=0)
        torch.testing.assert_close(initial, gmr.motion(y), atol=0, rtol=0)
        torch.testing.assert_close(half.motion(y), (initial + full.motion(y)) / 2)
        torch.testing.assert_close(full.motion(y), fresh.motion(y), atol=0, rtol=0)
        before, after = full.history['ot_displacement_rms']
        self.assertLess(after, before)
        self.assertFalse(fresh.motion.freeze_velocity)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.pt'
            save_checkpoint(full, path)
            loaded = load_checkpoint(path)
        self.assertTrue(loaded.motion.freeze_velocity)
        future = predict(loaded, self.end, (2., 4.), seed=11)[4.]
        torch.testing.assert_close(future.z, self.end.z + 3 * full.motion(self.end.z))
        self.assertIsNone(loaded.growth)

    def test_ot_calibration_rejects_incompatible_coordinates_and_strength(self):
        snapshots = (self.source, self.end)
        gmr = initialize_dynamics(snapshots, replace(self.cfg, drift='gmr_affine'))
        ot = fit(snapshots, replace(self.cfg, drift='local_ot'))
        with self.assertRaises(ValueError):
            calibrate_gmr_displacement(gmr, replace(ot, representation_id='other'))
        with self.assertRaises(ValueError):
            calibrate_gmr_displacement(gmr, ot, strength=1.1)
        with self.assertRaises(ValueError):
            calibrate_gmr_displacement(gmr, strength=.5)


if __name__ == '__main__':
    unittest.main()
