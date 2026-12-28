from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
from scipy import sparse
import torch

from embryo_dynamics.contracts import ParticleState, Snapshot
from embryo_dynamics.full_gene_transport import fit_tables, geometry_id, transfer_to_h5ad
from embryo_dynamics.predict import predict
from embryo_dynamics.stage3a_independent import latent_checks, selection_key
from embryo_dynamics.train import FitConfig, fit, load_checkpoint, save_checkpoint


class WithinTypeKernelTests(unittest.TestCase):
    def setUp(self):
        x = torch.tensor([[0.], [.2], [1.], [1.2]], dtype=torch.float64)
        vocab = ('shared', 'early', 'late')
        self.snaps = (Snapshot(x, torch.tensor([0, 1, 0, 1]), 0, 'toy', vocab),
                      Snapshot(x + .3, torch.tensor([2, 0, 2, 0]), 1, 'toy', vocab))
        self.model = fit(self.snaps, FitConfig(drift='prototype_uot', uot_within_type_kernel=True,
                         prototype_count=4, readout_steps=1, latent_scale_mode='isotropic', uot_growth=True))

    def test_mask_and_per_row_global_fallback_at_each_endpoint(self):
        motion = self.model.motion
        query = self.snaps[0].z[:3]
        labels = torch.tensor([0, 1, 2])
        for forward in (True, False):
            centers, mass, kinds = ((motion.centers0, motion.mass0, motion.labels0) if forward else
                                    (motion.centers1, motion.mass1, motion.labels1))
            logit = mass.log() - torch.cdist(query, centers).square() / (2 * motion.median_nn.square())
            expected = logit.softmax(1)
            for i, label in enumerate(labels):
                same = kinds == label
                if same.any():
                    expected[i] = 0
                    expected[i, same] = logit[i, same].softmax(0)
            actual = motion.kernel_weights(query, forward, labels)
            torch.testing.assert_close(actual, expected)
            for invalid in (None, labels[:2], labels[:, None], labels.float()):
                with self.assertRaises(ValueError):
                    motion.kernel_weights(query, forward, invalid)

    def test_resampled_displacement_and_growth_use_the_same_source_labels(self):
        model = self.model
        for source in self.snaps:
            forward = source.time == 0
            mode = 'e85_to_e95_eval' if forward else 'extrapolate'
            horizon = 1. if forward else .75
            for n in (None, 17):
                rows = (torch.arange(len(source.z)) if n is None else torch.multinomial(
                    ParticleState.from_snapshot(source).weight, n, True, generator=torch.Generator().manual_seed(7)))
                initial = model.to_work(source.z[rows])
                labels = source.cell_type[rows]
                velocity, rate = model.motion.fields(initial, forward, labels)
                torch.testing.assert_close(model.growth_rate(source.z[rows], labels=labels, forward=forward), rate)
                target = source.time + 1
                pred = predict(model, source, [target], seed=7, n_particles=n, mode=mode)[target]
                torch.testing.assert_close(pred.z, model.to_raw(initial + horizon * velocity))
                torch.testing.assert_close(pred.weight, (horizon * rate).softmax(0))

    def test_legacy_hash_checkpoint_roundtrip_and_config_validation(self):
        model = self.model
        motion = model.motion
        with self.assertRaises(ValueError):
            FitConfig(uot_within_type_kernel=True)
        with self.assertRaises(ValueError):
            FitConfig(drift='prototype_uot', uot_within_type_kernel=1)
        digest = sha256()
        for key in ('centers0', 'centers1', 'mass0', 'mass1', 'labels0', 'labels1', 'p_forward',
                    'p_backward', 'median_nn'):
            digest.update(getattr(motion, key).numpy().tobytes())
        digest.update(np.float64(model.config.uot_bandwidth).tobytes())
        legacy = digest.hexdigest()
        digest.update(b'within_type_kernel=1')
        self.assertEqual(geometry_id(motion), digest.hexdigest())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_checkpoint(model, root / 'new.pt')
            restored = load_checkpoint(root / 'new.pt')
            self.assertEqual(restored.config, restored.motion.cfg)
            self.assertEqual(geometry_id(restored.motion), digest.hexdigest())
            motion.cfg = replace(model.config, uot_within_type_kernel=False)
            self.assertEqual(geometry_id(motion), legacy)
            with self.assertRaises(ValueError):
                save_checkpoint(model, root / 'mismatch.pt')
            payload = torch.load(root / 'new.pt', weights_only=True)
            del payload['config']['uot_within_type_kernel']
            torch.save(payload, root / 'old.pt')
            old = load_checkpoint(root / 'old.pt')
            self.assertFalse(old.config.uot_within_type_kernel)
            self.assertEqual(geometry_id(old.motion), legacy)
            self.assertTrue(torch.all(old.motion.kernel_weights(self.snaps[0].z, True) > 0))

    def test_table_guard_and_resampled_block_labels(self):
        model, source = self.model, self.snaps[0]
        # A nonuniform field forces repeated and omitted sources in the expression writer.
        motion = model.motion
        motion.rate0.copy_(torch.where(motion.labels0 == 0, .4, -.4))
        genes = np.array(['g1', 'g2'])
        x = sparse.csc_matrix(np.array([[1., 0.], [2., 1.], [0., 2.], [1., 1.]], dtype='f4'))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / f'{i}.h5ad' for i in range(2)]
            for path in paths:
                ad.AnnData(x).write_h5ad(path)
            group = [torch.cdist(model.to_work(s.z), c).argmin(1).numpy()
                     for s, c in zip(self.snaps, (motion.centers0, motion.centers1))]
            table = root / 'local.h5'
            fit_tables(paths, [np.arange(4)] * 2, group, motion, table, genes)
            # Four consecutive high-mass particles span more than five equal-mass intervals.
            order = np.tile([0, 2, 0, 2, 1, 3, 1, 3], 4)
            snap = replace(source, z=source.z[order], cell_type=source.cell_type[order])
            def transfer(fitted, dest):
                return transfer_to_h5ad(table, fitted, snap, x.tocsr()[order], order.astype(str), genes,
                                        1, 'e85_to_e95_eval', root / dest, seed=17, batch_size=4)
            with patch.object(motion, 'kernel_weights', wraps=motion.kernel_weights) as called:
                idx, _ = transfer(model, 'new.h5ad')
                self.assertLess(len(np.unique(idx)), len(idx))
                calls = called.call_args_list[1:]  # First call computes latent growth for the full input.
                self.assertEqual(len(calls), 8)
                for j, call in enumerate(calls):
                    rows = idx[4*j:4*j+4]
                    torch.testing.assert_close(call.args[0], model.to_work(snap.z[rows]))
                    torch.testing.assert_close(call.kwargs['labels'], snap.cell_type[rows])
            motion.cfg = replace(model.config, uot_within_type_kernel=False)
            with self.assertRaisesRegex(ValueError, 'geometry'):
                transfer(replace(model, config=motion.cfg), 'old.h5ad')


class QualificationTests(unittest.TestCase):
    def test_exact_gate_boundaries_and_three_ranking_keys(self):
        kinds = ['Blood'] + [str(i) for i in range(10)]
        early = dict(measured_types=sorted(kinds), latent_and_direction=dict(variance_ratio_closed=[.85, 1.15],
                     min_cosine_at_least=dict(zero=.655), blood_cosine_at_least=.8, sw_at_most=dict(zero=.5237)))
        m = dict(variance_ratio=.85, cosines={t: .655 for t in kinds}, sw=.5237, copy_sw=.8)
        m['cosines']['Blood'] = .8
        self.assertTrue(all(latent_checks(m, 'zero', early).values()))
        below = dict(m, variance_ratio=np.nextafter(.85, 0.), sw=np.nextafter(.5237, 1.))
        below['cosines'] = dict(m['cosines'], Blood=np.nextafter(.8, 0.))
        below['cosines']['0'] = np.nextafter(.655, 0.)
        self.assertEqual([k for k, v in latent_checks(below, 'zero', early).items() if not v],
                         ['variance', 'min_cosine', 'blood', 'sw_ceiling'])
        def candidate(sw, cosine, mmd):
            return dict(arms={a: dict(latent=dict(sw=s, cosines=dict(Blood=c)),
                                      expression=dict(scores=dict(mmd_u=d)))
                              for a, s, c, d in zip(('zero','growth'), sw, cosine, mmd)})
        first = candidate([.4,.5], [.8,.81], [.01,.03])
        worse_mmd = candidate([.3,.5], [.8,.85], [.005,.04])
        worse_cos = candidate([.2,.5], [.79,.99], [.001,.001])
        worse_sw = candidate([.51,.1], [.9,.9], [.0001,.0001])
        self.assertEqual(sorted([worse_sw, worse_cos, worse_mmd, first], key=selection_key),
                         [first, worse_mmd, worse_cos, worse_sw])
