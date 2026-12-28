from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
import tracemalloc
import unittest

import anndata as ad
import h5py
import numpy as np
from scipy import sparse
from scipy.special import logit
import torch

from embryo_dynamics.contracts import Snapshot
from embryo_dynamics.train import FitConfig, fit
from embryo_dynamics.stage4 import selected_input

from embryo_dynamics.expression_transport import coupled_hurdle_transfer
from embryo_dynamics.full_gene_transport import (
    FIELDS, MODES, LocalMixture, SelectedCSC, endpoint, fit_tables, mix_parameters, parameter_tile, prototype_stats, transfer_to_h5ad,
)


class FullGeneTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0, 0, 1, 1, 0], [0, 0, 3, 0, 1], [0, 0, 6, 2, 0],
                           [0, 2, 0, 0, 1], [0, 0, 0, 1, 4], [0, 0, 1, 4, 0]], dtype='f4')
        self.y = self.x[:, [0, 0, 4, 2, 3]].copy()
        self.a = np.array([0, 0, 0, 1, 1, 1])
        self.labels = [np.array([0, 1]), np.array([2, 1])]
        self.conds = [np.array([[.25, .75], [.60, .40]]), np.array([[.05, .95], [.35, .65]])]

    def stats(self, x):
        return prototype_stats(sparse.csr_matrix(x), self.a, 2, block_size=2)

    def groups(self, x, y, labels=None, conds=None):
        groups = {k: {} for k in MODES}
        for mode, field, table in parameter_tile([self.stats(x), self.stats(y)],
                                                self.labels if labels is None else labels,
                                                self.conds if conds is None else conds):
            groups[mode][field] = table
        return [groups[k] for k in MODES]

    def test_sparse_moments_match_dense_oracle_with_explicit_zeros(self):
        rr, cc = np.nonzero(self.x)
        matrix = sparse.csr_matrix((np.r_[0., self.x[rr, cc]], (np.r_[0, rr], np.r_[0, cc])),
                                   shape=self.x.shape)
        actual = prototype_stats(matrix, self.a, 2, block_size=1)
        for k in range(2):
            z = self.x[self.a == k].astype('f8')
            l = np.log(z, where=z > 0, out=np.zeros_like(z))
            for found, expected in zip(actual[1:5], [(z > 0).sum(0), z.sum(0), l.sum(0), (l*l).sum(0)]):
                self.assertLess(float(np.max(np.abs(found[k] - expected))), 1e-6)
        np.testing.assert_array_equal(actual.cap, self.x.max(0))

    def test_selected_csc_never_uses_excluded_values(self):
        data = np.vstack([self.x[:3], np.full(5, np.nan), self.x[3:]])
        with TemporaryDirectory() as d:
            path = Path(d) / 'source.h5ad'
            ad.AnnData(sparse.csc_matrix(data)).write_h5ad(path, compression='lzf')
            with h5py.File(path) as f:
                rows = SelectedCSC(f['X'], [0, 1, 2, 4, 5, 6])
                x = sparse.hstack([rows.tile(0, 2), rows.tile(2, 5)]).toarray()
                np.testing.assert_array_equal(x, self.x)
                np.testing.assert_array_equal(rows.tile(0, 1).toarray(), 0)
                with self.assertRaises(ValueError):
                    SelectedCSC(f['X'], [0, 0])

            # Read-back also compacts stored zeros and duplicates, preserving row order.
            matrix = sparse.csc_matrix((np.array([0., 1., 2., np.nan, 2., 4.]),
                                        np.array([0, 0, 0, 1, 0, 2]), np.array([0, 4, 6])), shape=(3, 2))
            ad.AnnData(matrix).write_h5ad(path)
            np.testing.assert_array_equal(selected_input(path, [0, 2]).toarray(), [[3, 2], [0, 4]])

    def test_forward_and_backward_deltas_against_scalar_eb(self):
        groups = self.groups(self.x, self.y)
        # One shared and one one-sided type in each stage, asymmetric conditionals.
        for j in (1, 2, 3):
            col = np.concatenate((self.x[:, j], self.y[:, j]))
            prior = col[col > 0].mean(dtype=np.float64)
            def stats(z):
                pos = z[z > 0]
                return len(z), len(pos), (len(pos)+.5)/(len(z)+1), (pos.sum() + prior)/(len(pos)+1)
            for i, group in enumerate(groups):
                stages = [self.x, self.y]
                for k in (0, 1):
                    n, npos, p, m = stats(stages[i][self.a == k, j])
                    targets = [stats(stages[1-i][self.a == h, j]) for h in (0, 1)]
                    q = self.conds[i][k]
                    mapped_p = sum(q[h]*v[2] for h, v in enumerate(targets))
                    mapped_m = sum(q[h]*v[2]*v[3] for h, v in enumerate(targets)) / mapped_p
                    eff = min(n, 1/sum(q[h]**2/v[0] for h, v in enumerate(targets)))
                    effpos = min(npos, eff*mapped_p)
                    dp = (1 if i else -1)*(logit(p)-logit(mapped_p))
                    dm = (1 if i else -1)*np.log(m/mapped_m)
                    cp = cm = 0.
                    if k == 1:
                        _, _, p0, m0 = stats(self.x[self.a == 1, j])
                        _, _, p1, m1 = stats(self.y[self.a == 1, j])
                        cp, cm = logit(p1)-logit(p0), np.log(m1/m0)
                    attenuation = .25 if i == 1 and k == 0 else 1.
                    self.assertAlmostEqual(group['delta_p'][k,j], attenuation*(eff*dp+30*cp)/(eff+30), places=6)
                    self.assertAlmostEqual(group['delta_m'][k,j], attenuation*(effpos*dm+30*cm)/(effpos+30), places=6)

    def test_single_positive_global_sd_and_prototype_sd_fallback(self):
        groups = self.groups(self.x, self.y)
        for g in groups:
            self.assertTrue(all(np.isfinite(g[k]).all() for k in FIELDS))
            np.testing.assert_array_equal(g['sigma'][:, :2], np.float32(.1))
            for k in FIELDS[:-1]:
                np.testing.assert_array_equal(g[k][:, 0], 0)
            for j in (2, 3, 4):
                z = np.concatenate((self.x[:,j], self.y[:,j]))
                sd = np.clip(np.std(np.log(z[z>0].astype('f8')), ddof=1), .1, 2.)
                np.testing.assert_allclose(g['sigma'][:,j], sd, atol=1e-6)
        x = np.concatenate((self.x, self.x, self.x))
        a = np.tile(self.a, 3)
        s = prototype_stats(sparse.csr_matrix(x), a, 2)
        g = {k:v for mode,k,v in parameter_tile([s,s], self.labels, self.conds) if mode == MODES[0]}
        np.testing.assert_allclose(g['sigma'][0,2], np.std(np.log(x[a == 0,2].astype('f8')), ddof=1))

    def test_rare_mixing_has_no_additive_denominator(self):
        p = np.array([[1e-4, .9], [1e-4, .1]], dtype='f4')
        m = np.array([[7., 2.], [7., 10.]], dtype='f4')
        w = np.array([[.2, .8]], dtype='f4')
        mixed = mix_parameters(w, [p,p*m,p,p*m,p*0+.75], np.array([True, True]))
        np.testing.assert_allclose(mixed[1], [[7., (.18*2 + .08*10)/.26]], rtol=2e-7)
        np.testing.assert_allclose(np.exp(mixed[4] + .5*mixed[5]**2), mixed[3], rtol=2e-7)

    def test_exact_identity_for_zero_horizon_and_for_diagonal_coupling(self):
        observed = self.x.copy()
        observed[0,0] = 150 # training-zero passthrough
        observed[1,2] = 100 # held-out positive above the training cap
        cap = np.maximum(self.x.max(0), self.y.max(0))
        w = np.random.default_rng(42).dirichlet([.5,.5], len(observed)).astype('f4')
        diagonal = self.groups(self.x, self.x, [self.labels[0]]*2, [np.eye(2)]*2)
        for h, groups in [(0, self.groups(self.x, self.y)), (1.38, diagonal)]:
            for g in groups:
                if h:
                    self.assertLess(max(np.abs(g[k]).max() for k in ('delta_p','delta_m')), 1e-6)
                with TemporaryFile() as stream:
                    params = LocalMixture(stream, g, h).parameters(w, cap > 0)
                output = coupled_hurdle_transfer(observed, *params, cap, np.random.default_rng(2))
                np.testing.assert_array_equal(output.toarray(), observed)

    def test_float32_round_trip_without_shortcut(self):
        rng = np.random.default_rng(9)
        p = np.r_[0., 1e-4, 1-1e-4, rng.uniform(.01, .99, 20)].astype('f4')
        m = np.exp(rng.uniform(-6, 6, len(p))).astype('f4')
        m[0] = 0.
        p2, m2 = endpoint(p, m, p*0, m*0, 1., shortcut=False)
        self.assertLess(np.max(np.abs(p2-p)), 1e-5)
        self.assertLess(np.max(np.abs(m2[1:]/m[1:]-1)), 1e-5)

    def test_batch_memory_with_512_prototypes_and_32285_genes(self):
        shape = (512, 32285)
        group = {k: np.broadcast_to(np.float32(v), shape) for k, v in
                 zip(FIELDS, (.12, 1.3, .03, -.01, .7))}
        rng = np.random.default_rng(42)
        x = sparse.random(64, shape[1], density=.12, random_state=5, dtype='f4', format='csr')
        cap = np.full(shape[1], 3, dtype='f4')
        w = rng.dirichlet(np.ones(512), 64).astype('f4')
        with TemporaryFile() as stream:
            mixture = LocalMixture(stream, group, 1)
            tracemalloc.start()
            try:
                params = mixture.parameters(w, cap > 0)
                result = coupled_hurdle_transfer(x, *params, cap, rng)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        self.assertEqual(result.shape, x.shape)
        print(f'512 prototypes, 64 cells, 32285 genes: batch traced peak {peak} bytes')
        self.assertLess(peak, 80_000_000)

    def test_serialized_extrapolation_replay_and_zero_day_passthrough(self):
        z = torch.tensor([[0.], [.3], [.6], [2.], [2.3], [2.6]], dtype=torch.float64)
        labels = torch.tensor(self.a)
        s0 = Snapshot(z, labels, 0, 'toy', ('left','right'))
        s1 = Snapshot(z+.3, labels, 1, 'toy', ('left','right'))
        model = fit((s0,s1), FitConfig(drift='prototype_uot', prototype_count=6, readout_steps=1, uot_growth=True))
        genes = np.array(list('abcde'))
        bars = np.array([str(i) for i in range(len(z))])
        with TemporaryDirectory() as d:
            root = Path(d)
            paths = [root / f'{i}.h5ad' for i in range(2)]
            for path, data in zip(paths, (self.x,self.y)):
                ad.AnnData(sparse.csc_matrix(data)).write_h5ad(path)
            tables = root / 'tables.h5'
            assignments = [torch.cdist(model.to_work(s.z), centers).argmin(1).numpy()
                           for s, centers in ((s0, model.motion.centers0), (s1, model.motion.centers1))]
            fit_tables(paths, [np.arange(len(z))]*2, assignments, model.motion, tables, genes, tile_width=2)
            observed = self.y.copy()
            observed[3,0] = 91
            def output(target, tag, batch):
                path = root / f'{tag}.h5ad'
                idx, _ = transfer_to_h5ad(tables, model, s1, sparse.csr_matrix(observed), bars, genes,
                                          target, 'extrapolate', path, batch_size=batch)
                result = ad.read_h5ad(path)
                np.testing.assert_array_equal(result.obs['E9.5_source_barcode'], bars[idx])
                return result.X.toarray()
            np.testing.assert_array_equal(output(1, 'now', 2), observed)
            for day in (2,4):
                first = output(day, f'day{day}', 3)
                np.testing.assert_allclose(output(day, f'replay{day}', 3), first, atol=0, rtol=0)
                np.testing.assert_allclose(output(day, f'row{day}', 1), first, atol=2e-6, rtol=2e-6)
            with self.assertRaises(FileExistsError):
                output(1, 'now', 2)
