import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import h5py
import numpy as np
from scipy import sparse

from embryo_dynamics import expression_transport as transport
from encoder_decoder_v1 import EncoderDecoder


class CoordinateDecoder:
    """Expose the input coordinate as both the opening probability and one scaling factor."""
    output_genes = ['marker', 'new']
    latent_dim = 1
    _arrays = {'positive_max': np.array([100., 100.])}

    def decode(self, z, *, batch_size, return_parameters):
        assert return_parameters
        t = z[:, 0]
        ones = np.ones((len(z), 2))
        return dict(X=ones, probability=np.column_stack([np.ones(len(z)), t]),
                    positive_mean=np.column_stack([1 + t, np.ones(len(z))]),
                    positive_log_mean=np.zeros_like(ones), positive_log_sd=np.zeros_like(ones))


class ExpressionTransportTests(unittest.TestCase):
    def project(self, x, target=10000., change=False):
        return transport.coupled_hurdle_transfer(
            np.asarray(x, dtype='f4'), .5, 1, .7 if change else .5, 2 if change else 1,
            0, 1, np.ones(len(x[0])), np.random.default_rng(42), renormalize_target_sum=target)

    def test_cp10k_row_mass(self):
        out = self.project([[.01, 3, 0], [1, 0, 1], [800, 799, 0]])
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(np.expm1(out.toarray().astype('f8')).sum(axis=1), 10000., rtol=1e-4)

    def test_cp10k_preserves_sampled_support(self):
        x = [[0, 3, 1], [1, 0, 0], [800, 1, 0]]
        old, new = self.project(x, None, True), self.project(x, 10000., True)
        np.testing.assert_array_equal(old.indices, new.indices)
        np.testing.assert_array_equal(old.indptr, new.indptr)

    def test_cp10k_identity(self):
        x = np.log1p(np.array([[9999., 1, 0], [10, 0, 9990.]], dtype='f4'))
        np.testing.assert_array_equal(self.project(x).toarray(), x)

    def test_cp10k_zero_and_invalid_targets(self):
        self.assertEqual(self.project([[0, 0]]).nnz, 0)
        for value in (0, -1, np.inf, -np.inf, np.nan, True, '10000', [10000]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.project([[1, 2]], value)

    def test_strict_identity_including_above_cap_and_training_zero(self):
        x = np.array([[0, 3.00001, 2, 0], [1, 0, 0, 5]], dtype='f4')
        for mode in ('sample', 'mean'):
            for source in (x, sparse.csr_matrix(x)):
                out = transport.coupled_hurdle_transfer(source, [0, .4, 1, 0], [1, 2, 0, 0],
                            [0, .4, 1, 0], [1, 2, 0, 0], 0, 1, np.array([3,3,0,0]),
                            np.random.default_rng(42), mode)
                self.assertEqual(np.abs(out.toarray() - x).max(), 0.)
                self.assertEqual(out.dtype, x.dtype)
                self.assertTrue(sparse.isspmatrix_csr(out))

    def test_scaling_with_equal_probabilities_and_safe_fallbacks(self):
        x = np.array([[2,2,2,2,7,2,2,2], [0]*8], dtype='f4')
        p = np.array([1.,.5,.4,1,1,0,1,.6])
        out = transport.coupled_hurdle_transfer(x, p, [2,2,1,1,1,0,1e-10,2], p,
                [3,1,12,12,2,2,2,3], 0, 1, [9,9,15,4,5,3,4,0], np.random.default_rng(4))
        np.testing.assert_array_equal(out.toarray(), [[3,1,10,4,7,2,2,2],[0]*8])

    def test_detection_extremes_training_zero_and_mean_cap(self):
        x = np.array([[0,3,0,7,0,2]], dtype='f4')
        out = transport.coupled_hurdle_transfer(x, [0,1,0,1,0,1], 1, [1,0,1,0,1,0], 10,
                    0, 1, [4,4,0,0,-1,-1], np.random.default_rng(8), 'mean')
        np.testing.assert_array_equal(out.toarray(), [[4,0,0,7,0,2]])

    def test_up_and_down_marginals_in_50000_cells(self):
        n = 50_000
        x = np.zeros((n, 2), dtype='f4')
        x[:5000, 0] = 2
        x[:12500, 1] = 2
        out = transport.coupled_hurdle_transfer(x, [.10,.25], 2, [.25,.10], 2, 0, 1, [4,4],
                                                np.random.default_rng(29), 'mean').toarray()
        rates = (out > 0).mean(axis=0)
        np.testing.assert_allclose(rates, [.25,.10], rtol=0, atol=.005)
        changes = (out - x).mean(axis=0)
        np.testing.assert_allclose(changes, [.30,-.30], rtol=0, atol=.01)
        self.assertLess(abs(changes.sum()), .013)
        print(f'50k up/down rates={rates.tolist()} mean changes={changes.tolist()}')

    def test_fixed_parameter_mapping_and_sampled_capped_expectation(self):
        decoder = EncoderDecoder.load()
        z = np.stack([np.zeros(decoder.latent_dim), np.ones(decoder.latent_dim)]).astype('f4')
        a, b = [decoder.decode(t, batch_size=8, return_parameters=True) for t in (z, z[::-1])]
        with patch.object(transport, 'coupled_hurdle_transfer', wraps=transport.coupled_hurdle_transfer) as core:
            transport.transfer_with_fixed_decoder(decoder, sparse.csr_matrix((2,len(decoder.output_genes))),
                    z, z[::-1], [1,1], np.random.default_rng(1), np.random.default_rng(2))
        args = core.call_args.args
        sigma = np.exp(b['positive_log_sd'])
        self.assertTrue((sigma > 0).all())
        cap = decoder._arrays['positive_max']
        for actual, expected in zip(args[1:8], (a['probability'],a['positive_mean'],b['probability'],
                                                b['positive_mean'],b['positive_log_mean'],sigma,cap)):
            np.testing.assert_array_equal(actual, expected)
        # One real gene with appreciable upper-tail clipping, replicated for a conditional-moment check.
        mu = b['positive_log_mean'][0]
        tail = (np.log(np.maximum(cap, 1.e-10)) - mu) / sigma[0]
        j = np.flatnonzero((cap > 0) & (sigma[0] > .25) & (tail > .3) & (tail < 1.8))[0]
        n = 50000
        out = transport.coupled_hurdle_transfer(np.zeros((1,n), dtype='f4'), 0, 1, 1,
                    b['positive_mean'][0,j], mu[j], sigma[0,j], np.full(n,cap[j]),
                    np.random.default_rng(17)).data
        self.assertEqual(len(out), n)
        self.assertTrue(np.isfinite(out).all() and (out > 0).all() and out.max() <= cap[j])
        self.assertLess(abs(out.mean() - b['positive_mean'][0,j]), 5 * out.std() / np.sqrt(n))
        print(f'capped positive expectation={b["positive_mean"][0,j]:.6f} sample={out.mean():.6f} sigma={sigma[0,j]:.6f}')

    def test_systematic_mass_uniform_order_and_single_phase(self):
        for w, n in [([1,1,1],3), ([0,.73,0,.17,.1],197)]:
            rng = np.random.default_rng(76)
            control = np.random.default_rng(76)
            idx = transport.systematic_resample_indices(w, n, rng)
            control.random()
            self.assertEqual(rng.random(), control.random())
            self.assertTrue((np.diff(idx) >= 0).all())
            self.assertTrue((abs(np.bincount(idx, minlength=len(w)) - n*np.array(w)/sum(w)) < 1).all())
            if n == 3:
                np.testing.assert_array_equal(idx, np.arange(3))
        for w in ([0,0], [-1,2], [], [np.nan,1], [np.inf]):
            with self.assertRaises(ValueError):
                transport.systematic_resample_indices(w, 1, np.random.default_rng(1))

    def test_resample_before_transfer_with_independent_duplicates_and_h5ad(self):
        x = sparse.csr_matrix([[2.,0],[10,0],[4,0],[21,0]])
        start = np.array([[0.],[.25],[0.],[0.]])
        end = np.array([[1.],[.25],[0.],[1.]])
        decoder = CoordinateDecoder()
        def execute(batch):
            return transport.transfer_with_fixed_decoder(decoder, x, start, end, [3,1,0,0],
                         np.random.default_rng(17), np.random.default_rng(29), batch_size=batch)
        result = execute(2)
        np.testing.assert_array_equal(result.source_indices, [0,0,0,1])
        self.assertAlmostEqual(result.pre_resample_ess, 1.6)
        pred = result.expression.toarray()
        np.testing.assert_array_equal(pred[:,0], [4,4,4,10])
        self.assertEqual(pred[-1,1], 0.)
        self.assertEqual(len(set(pred[:3,1])), 3)
        np.testing.assert_array_equal(execute(1).expression.toarray(), pred)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'out.h5ad'
            transport.write_transfer_h5ad(path, result, decoder.output_genes, ['a','b','c','d'], 'E9.5')
            loaded = ad.read_h5ad(path)
            self.assertTrue(sparse.isspmatrix_csr(loaded.X))
            np.testing.assert_array_equal(loaded.X.toarray(), pred)
            np.testing.assert_array_equal(loaded.var_names, decoder.output_genes)
            np.testing.assert_array_equal(loaded.obs['source_particle_index'], result.source_indices)
            np.testing.assert_array_equal(loaded.obs['E9.5_source_barcode'], ['a','a','a','b'])
            self.assertEqual(loaded.uns['pre_resample_ess'], result.pre_resample_ess)
            with h5py.File(path) as f:
                self.assertTrue(all(f['X'][k].compression == 'lzf' for k in ('indptr','indices','data')))
