from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from embryo_dynamics.contracts import Snapshot
from embryo_dynamics.growth.estimate import GrowthFitConfig
from embryo_dynamics.growth.joint import fit_joint_growth
from embryo_dynamics.predict import predict
from embryo_dynamics.train import FitConfig, fit, load_checkpoint, save_checkpoint


class FreezeFactorPilotTests(unittest.TestCase):
    def test_frozen_factor_survives_training_and_checkpoint_handoff(self):
        rng = torch.Generator().manual_seed(17)
        snapshots = tuple(
            Snapshot(torch.randn(24, 30, dtype=torch.float64, generator=rng),
                     torch.arange(24) % 3, time, 'pilot', ('A', 'B', 'C'))
            for time in (0, 1)
        )
        cfg = FitConfig(drift='type_dissipative', freeze_dissipative_factor=True,
                        dissipative_kappa=0.125, readout_steps=2, warmup_steps=1,
                        joint_steps=1, batch_size=16, max_step=0.5)

        def check_factor(step, fitted):
            with self.subTest(step=step, growth=fitted.growth is not None):
                factor = fitted.motion.factor
                self.assertFalse(factor.requires_grad)
                self.assertEqual(torch.count_nonzero(factor).item(), 0)
                matrix = fitted.motion.matrix()
                spectrum = torch.linalg.eigvalsh((matrix + matrix.T) / 2)
                torch.testing.assert_close(spectrum, matrix.new_full((30,), -cfg.dissipative_kappa),
                                           rtol=0, atol=0)

        def roundtrip(fitted, path):
            save_checkpoint(fitted, path)
            payload = torch.load(path, weights_only=True)
            self.assertEqual(payload['format'], 6)
            self.assertIn('factor', payload['state'])
            restored = load_checkpoint(path)
            self.assertTrue(restored.config.freeze_dissipative_factor)
            torch.testing.assert_close(restored.motion.state_dict(), fitted.motion.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(restored.motion.matrix(), fitted.motion.matrix(), rtol=0, atol=0)
            before, after = (predict(model, snapshots[0], [1], seed=17)[1] for model in (fitted, restored))
            for name in ('z', 'weight', 'type_probs'):
                torch.testing.assert_close(getattr(after, name), getattr(before, name), rtol=0, atol=0)
            return restored

        with TemporaryDirectory() as tmp:
            zero = fit(snapshots, cfg, on_checkpoint=check_factor)
            restored = roundtrip(zero, Path(tmp) / 'zero.pt')
            joint = fit_joint_growth(restored, snapshots, GrowthFitConfig('type_constant', steps=2),
                                     seed=17, on_checkpoint=check_factor)
            roundtrip(joint, Path(tmp) / 'joint.pt')
