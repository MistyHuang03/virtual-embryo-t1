"""Synthetic-only Route5 mathematics, selection, inference and scope tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from embryo_dynamics.route5_fit import candidate_summary, choose, folds_for
from embryo_dynamics.route5_model import AffineBW, bures, fit
from embryo_dynamics.route5_protocol import CODE, STAGE0, allowed_files, latent_path


class Route5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.vocab = np.array(['a', 'b', 'c', 'd', 'rare', 'new', 'lost'])
        cls.tx = np.repeat(cls.vocab, [20, 33, 45, 28, 19, 0, 5])
        cls.ty = np.repeat(cls.vocab, [85, 24, 21, 28, 23, 8, 0])
        cls.x = rng.normal(size=(len(cls.tx), 3)) + np.searchsorted(np.sort(cls.vocab), cls.tx)[:, None]
        cls.y = rng.normal(size=(len(cls.ty), 3)) * [2., .7, .9] + 1 + np.searchsorted(np.sort(cls.vocab), cls.ty)[:, None]
        cls.m = fit(cls.x, cls.tx, cls.y, cls.ty, (20, .05, 1.), 'toy')

    def test_spd_and_shrinkage(self):
        m = self.m
        np.testing.assert_array_equal(m.names[m.anchors], ['a', 'b', 'c', 'd'])
        for anchor_pos, j in enumerate(m.anchors):
            sx, sy = self.tx == m.names[j], self.ty == m.names[j]
            x, y = self.x[sx], self.y[sy]
            w = min(len(x), len(y)) / (min(len(x), len(y)) + 20)
            delta = w * (y.mean(0) - x.mean(0)) + (1-w) * (self.y.mean(0) - self.x.mean(0))
            np.testing.assert_allclose(delta, m.delta[j])
            for i, (z, full) in enumerate(((x, self.x), (y, self.y))):
                g = np.cov(full.T)
                expected = .95 * (w * np.cov(z.T) + (1-w) * g) + .05 * g.trace()/3 * np.eye(3)
                np.testing.assert_allclose(m.regularized[i, anchor_pos], expected)
            a = m.operator[j]
            self.assertGreater(np.linalg.eigvalsh(a).min(), 0)
            np.testing.assert_allclose(a @ m.regularized[0, anchor_pos] @ a, m.regularized[1, anchor_pos], atol=1e-12)
        np.testing.assert_allclose(bures(np.diag([4., 1.]), np.diag([1., 9.])), np.diag([.5, 3.]))

    def test_rare_new_and_lost(self):
        from scipy.linalg import logm, expm
        m = self.m
        centers = m.center[m.anchors]
        sigma = np.median([np.linalg.norm(a-b) for i,a in enumerate(centers) for b in centers[i+1:]])
        self.assertAlmostEqual(m.sigma, sigma)
        for name in ('rare', 'new', 'lost'):
            j = list(m.names).index(name)
            center = self.y[self.ty == name].mean(0) if name == 'new' else self.x[self.tx == name].mean(0)
            dsq = np.sum((centers-center)**2, axis=1)
            order = np.argsort(dsq)[:3]
            idx = m.anchors[order]
            pi = np.exp(-dsq[order]/(2*sigma**2))
            pi /= pi.sum()
            np.testing.assert_array_equal(m.neighbor_index[j], idx)
            np.testing.assert_allclose(m.neighbor_mass[j], pi)
            expected = expm(sum(p*logm(m.operator[i]) for p,i in zip(pi,idx)))
            np.testing.assert_allclose(m.operator[j], expected)
            w = m.shrinkage[j]
            np.testing.assert_allclose(m.delta[j], (1-w)*pi @ m.delta[idx] + w * (m.means[1,j]-m.means[0,j]))
            g = np.prod(m.growth[idx] ** pi)
            self.assertAlmostEqual(m.growth[j], np.clip(m.ratios[j]**w*g**(1-w), .5, 2))

    def test_actual_source_center_and_order(self):
        z, t = self.y[::-1], self.ty[::-1]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.npz'
            self.m.save(path)
            m = AffineBW.load(path)
            formal = m.predict_latent(z, t, source_stage='E9.5', model_id='toy')
            early = m.predict_latent(z, t, source_stage='E8.5', model_id='toy')
        self.assertGreater(np.max(abs(formal.z-early.z)), .01)
        for name in np.unique(t):
            j = list(m.names).index(name)
            mask = t == name
            np.testing.assert_allclose(formal.z[mask].mean(0) - z[mask].mean(0), m.delta[j])
            np.testing.assert_allclose(early.z[mask], m.center[j] + m.delta[j] + (z[mask]-m.center[j]) @ m.operator[j].T)
        rates = m.growth[np.searchsorted(m.names, t)]
        np.testing.assert_array_equal(formal.growth, rates/rates.sum())
        np.testing.assert_array_equal(formal.zero, np.full(len(z), 1/len(z)))
        for stage, space in [('E12.5', 'toy'), ('E9.5', 'other')]:
            with self.assertRaises(ValueError):
                m.predict_latent(z, t, source_stage=stage, model_id=space)

    def test_unseen_and_degenerate_neighbors(self):
        x = self.x[:25]
        m = fit(x, ['known']*25, x+1, ['known']*25, (50, .15, .85), 'toy')
        self.assertEqual(m.sigma, 0.)
        out = m.predict_latent(x, ['unknown']*25, source_stage='E9.5', model_id='toy')
        np.testing.assert_allclose(out.z, x+1)
        with self.assertRaises(ValueError):
            fit(x[:19], ['a']*19, x, ['a']*25, (50,.15,.85), 'toy')

    def test_selection_and_strata(self):
        labels = [self.tx, self.ty]
        for lab, folds, duplicate in zip(labels, folds_for(labels), folds_for(labels)):
            np.testing.assert_array_equal(folds, duplicate)
            for name in set(lab):
                counts = np.bincount(folds[lab == name], minlength=5)
                self.assertLessEqual(counts.max()-counts.min(), 1)
        def candidate(v0, v1, s0, s1):
            return candidate_summary([{'zero': dict(variance_ratio=v0, sw=s0+i),
                                       'growth': dict(variance_ratio=v1, sw=s1+i)} for i in range(5)])
        bad = candidate(.85, 1.15, .1, .1)
        good = candidate(.9, 1.1, .1, .5)
        better = candidate(1., 1.02, .2, .2)
        self.assertFalse(bad['eligible'])
        self.assertEqual(choose([bad, good, better, better]), 2)
        self.assertEqual(choose([candidate(.8, 1., 0, 0), bad]), 1)
        self.assertAlmostEqual(better['mean_sw'], 2.2)
        self.assertAlmostEqual(better['by_arm']['zero']['sw']['fold_sample_variance'], 2.5)

    def test_training_input_boundary(self):
        self.assertNotIn(STAGE0/'E8.5_holdout_rows.npy', allowed_files('fit'))
        for phase in ('fit', 'screen', 'replay'):
            self.assertNotIn(CODE/'data/E10.5_RNA.h5ad', allowed_files(phase))
            self.assertNotIn(CODE/'runs/v0.8.7-route4-precheck/metrics.csv', allowed_files(phase))
        with self.assertRaises(ValueError):
            latent_path('E10.5')

    def test_fixed_decoder_interface_on_synthetic_e95_source(self):
        from encoder_decoder_v1 import EncoderDecoder
        from scipy import sparse
        decoder = EncoderDecoder.load()
        rng = np.random.default_rng(5)
        x = rng.normal(size=(30, decoder.latent_dim))
        m = fit(x, ['a']*30, x+.1, ['a']*30, (50, .15, .85), decoder.model_id)
        expr = sparse.csr_matrix((np.full(3, np.log1p(10000), dtype='f4'), (np.arange(3), np.arange(3))),
                                 shape=(3, len(decoder.output_genes)))
        f, result = m.predict_expression(decoder, expr, decoder.output_genes, ['a']*3,
                                         source_stage='E9.5', arm='growth', output_seed=29)
        np.testing.assert_allclose(f.z, decoder.encode(expr, decoder.output_genes)+.1, atol=1e-7)
        np.testing.assert_array_equal(result.source_indices, np.arange(3))
        np.testing.assert_allclose(result.expression.astype('f8').expm1().sum(1), 10000., rtol=2e-6)
        with self.assertRaises(ValueError):
            m.predict_expression(decoder, expr, decoder.output_genes[::-1], ['a']*3,
                                 source_stage='E9.5', arm='growth', output_seed=17)
