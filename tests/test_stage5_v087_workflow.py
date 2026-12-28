"""Small H5ADs, deterministic toy trajectories and a scorer stub. No run directory is used."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
from scipy import sparse
import torch

from embryo_dynamics import stage5_v087 as cli
from embryo_dynamics import stage5_v087_predictions as forecasts
from embryo_dynamics import stage5_v087_protocol as protocol
from embryo_dynamics import stage5_v087_score as evaluation
from embryo_dynamics.expression_transport import ExpressionTransfer, transfer_with_fixed_decoder, write_transfer_h5ad
from embryo_dynamics.metrics.__main__ import read_expression
from embryo_dynamics.real_t1 import checksum, write_json
from embryo_dynamics.stage4 import read
from embryo_dynamics.stage5 import streams
from embryo_dynamics.stage5_v087_selection import B0, CP


class Decoder:
    output_genes = ['a', 'b', 'c']
    latent_dim = 30
    _arrays = {'positive_max': np.array([3, 3, 3])}

    def encode(self, x, panel):
        return np.tile(np.asarray(x.sum(axis=1)).reshape(-1, 1), (1, 30))

    def decode(self, z, **kwargs):
        p = np.broadcast_to(np.clip(.4 + z[:, :1] / 10, .1, .9), (len(z), 3))
        return dict(probability=p, positive_mean=p + 1, positive_log_mean=p * .1,
                    positive_log_sd=np.zeros_like(p), X=p)


FLOOR = dict(de_score=0., de_direction=0., mmd_u=.08798, variogram=.005726)
TOP = dict(de_score=1., de_direction=1., mmd_u=.025, variogram=.001)
SHIFT = dict(de_score=-.232, de_direction=.1011, mmd_u=.08082, variogram=.008888)
CANDIDATE = dict(de_score=.10, de_direction=.45, mmd_u=.055, variogram=.003)


class ScorerStub:
    def __init__(self, truth, reference, seed):
        assert seed == 0
        self.reference = reference

    def raw(self, x):
        if x is self.reference:
            return FLOOR
        if x[0, 0] == 99:
            return TOP
        if x[0, 0] == 88:
            return SHIFT
        return CANDIDATE


def trajectory(model, source, times, *, seed, extrapolate_alpha=1.):
    rng = np.random.default_rng(seed)
    delta = rng.normal(size=source.shape) * .1
    z = torch.tensor(source + extrapolate_alpha * (1. + delta), dtype=torch.float32)
    weights = torch.tensor([.18, .27, .33, .22])
    return {2: SimpleNamespace(z=z, weight=weights)}


class SyntheticWorkflow(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.stack = stack
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.code, self.output = tmp / 'code', tmp / 'out'
        self.code.mkdir()
        self.output.mkdir()
        early = self.code / 'approved-stage3'
        hist, evidence = self.code / 'historical', self.code / 'baseline'
        target = self.code / 'synthetic-target.h5ad'
        for module, name, value in [(protocol, 'CODE', self.code), (protocol, 'HISTORY', hist),
                                    (protocol, 'EVIDENCE', evidence), (protocol, 'EARLY', early),
                                    (protocol, 'STAGE3', self.code / 'weights'), (forecasts, 'CODE', self.code),
                                    (evaluation, 'EVIDENCE', evidence), (evaluation, 'TARGET', target)]:
            stack.enter_context(patch.object(module, name, value))
        self.early = early
        self.plan = protocol.jobs(early)
        genes = Decoder.output_genes
        rows = np.array([1, 2, 4, 5])
        z = np.arange(6 * 30).reshape(6, 30).astype('f4') / 50.
        bars = np.array(list('abcdef'))
        x = sparse.csr_matrix(np.array([[.4, .5, 0], [.3, 0, .7], [.8, .2, .4], [.2, .5, .6]], dtype='f4'))
        stage = SimpleNamespace(z=z, barcodes=bars, snapshot=lambda r, vocab: z[r])
        decoder = Decoder()
        stack.enter_context(patch.object(forecasts, 'source_data', return_value=(decoder, stage, rows, x, genes)))
        stack.enter_context(patch.object(forecasts, 'load_checkpoint', return_value=SimpleNamespace(type_vocab=[])))
        stack.enter_context(patch.object(forecasts, 'predict', side_effect=trajectory))
        for j in self.plan:
            if not j['archived']:
                continue
            path = self.code / j['archived']
            path.parent.mkdir(parents=True, exist_ok=True)
            if j['model']:
                inference, rr, rt = streams(j)
                end = trajectory(None, z[rows], [2], seed=inference)[2]
                r = transfer_with_fixed_decoder(decoder, x, z[rows], end.z.numpy(), end.weight.numpy(), rr, rt)
                write_transfer_h5ad(path, r, genes, bars[rows], 'E9.5')
                write_json(path.with_suffix('.json'), dict(ancestor_hash=forecasts.array_hash(r.source_indices)))
            else:
                matrix = x.copy()
                if j['arm'] == 'pseudobulk_shift':
                    matrix[0, 0] = 88
                a = ad.AnnData(matrix)
                a.var_names = genes
                a.obs['source_row'] = rows
                a.obs['E9.5_source_barcode'] = bars[rows]
                a.write_h5ad(path)
        # Unique synthetic rows per batch and half; the fixture avoids the official submission size limit.
        matrix = np.arange(12 * 3, dtype='f4').reshape(-1, 3)
        matrix[2::4, 0] = 99
        a = ad.AnnData(sparse.csr_matrix(matrix))
        a.var_names = genes
        a.write_h5ad(target)
        self.truth_hash = checksum(target)
        for i, b in enumerate(protocol.BATCHES):
            path = evidence / b
            path.mkdir()
            for n, offset in [('truth', 0), ('ceiling', 2)]:
                np.save(path / (n + '_rows.npy'), np.array([0, 1]) + 4*i + offset)
            write_json(path / 'metrics.json', dict(raw=dict(copy_last=FLOOR, ceiling=TOP, pseudobulk_shift=SHIFT)))
        stack.enter_context(patch.object(evaluation, '_panel', return_value=genes))
        stack.enter_context(patch.object(evaluation.EncoderDecoder, 'load', return_value=decoder))
        stack.enter_context(patch.object(evaluation, 'T1Scorer', ScorerStub))
        self.target_reads = []
        def read_small(path, panel, row_file=None, **kwargs):
            if path == target:
                self.target_reads.append(row_file)
                self.assertTrue((self.output / 'predictions-ready.json').is_file())
                self.assertTrue((self.output / 'target-access.json').is_file())
            return read_expression(path, panel, row_file)
        stack.enter_context(patch.object(evaluation, 'read_expression', read_small))
        def evidence_stub(early_root):
            return dict(jobs=protocol.jobs(early_root), target_sha256=self.truth_hash,
                        file_hashes={j['archived']: checksum(self.code / j['archived'])
                                     for j in self.plan if j['archived']})
        stack.enter_context(patch.object(protocol, 'evidence', evidence_stub))
        def suite(root):
            (root / 'pre-freeze-tests.log').write_text('Ran 1 test in 0.1s\n\nOK\n')
        stack.enter_context(patch.object(protocol, 'regression_log', suite))
        stack.enter_context(redirect_stdout(StringIO()))
        protocol.freeze(self.output, early)

    def cli(self, action, *extra):
        args = ['stage5_v087', action, '--output', str(self.output), *extra]
        with patch.object(sys, 'argv', args), patch.dict(os.environ), patch.object(cli.torch, 'set_num_threads'):
            cli.main()

    def test_interrupted_generation_scoring_target_barrier_report_replay(self):
        root = self.output
        first = next(j for j in self.plan if j['arm'] == CP)
        bundle = forecasts.bundle(root, first)
        inspect = forecasts.inspect_h5ad
        def stop(path, *args, **kwargs):
            if kwargs.get('paired_archive') is not None:
                raise InterruptedError
            return inspect(path, *args, **kwargs)
        with patch.object(forecasts, 'inspect_h5ad', stop), self.assertRaises(InterruptedError):
            forecasts.generate(root)
        self.assertFalse(bundle.exists())
        self.assertFalse((root / 'predictions-ready.json').exists())
        with self.assertRaises(FileNotFoundError):
            evaluation.score(root)
        self.assertEqual(self.target_reads, [])
        self.assertFalse((root / 'target-access.json').exists())
        forecasts.generate(root)
        f, seal = protocol.locked(root)
        entries, _ = forecasts.ready(root, f, seal)
        self.assertEqual(len(entries), 59)
        self.assertEqual(len(list((root / 'predictions').glob('*/prediction.h5ad'))), 45)
        for j in self.plan:
            if j['arm'] == CP:
                cp = entries[j['id']]
                old = entries[f"{B0}-t{j['train_seed']}-s{j['seed']}"]
                self.assertEqual(cp['ancestor_hash'], old['ancestor_hash'])
                self.assertEqual(cp['latent_hash'], old['latent_hash'])
                self.assertAlmostEqual(cp['median_expm1_sum'], 10000., delta=.02)
        # A stale ready manifest alone cannot authorize an open.
        receipt = bundle / 'receipt.json'
        old_receipt = receipt.read_bytes()
        write_json(receipt, dict(read(receipt), median_expm1_sum=1.))
        with self.assertRaisesRegex(ValueError, 'diagnostic'):
            evaluation.score(root)
        receipt.write_bytes(old_receipt)
        data = bundle / 'prediction.h5ad'
        old_bytes = data.read_bytes()
        data.write_bytes(old_bytes + b'changed')
        with self.assertRaisesRegex(ValueError, 'Checksum'):
            evaluation.score(root)
        self.assertFalse((root / 'target-access.json').exists())
        self.assertFalse(self.target_reads)
        data.write_bytes(old_bytes)

        publish = evaluation.publish
        def interrupt(path, value):
            if path.name == first['id'] + '.json' and path.parent.name == 'eval2':
                raise InterruptedError
            publish(path, value)
        with patch.object(evaluation, 'publish', interrupt), self.assertRaises(InterruptedError):
            evaluation.score(root)
        checkpoint = root / 'eval1' / (first['id'] + '.json')
        first_score = checkpoint.read_bytes()
        self.assertTrue(self.target_reads)
        with self.assertRaises(FileNotFoundError):
            evaluation.report(root)
        write_json(checkpoint, dict(read(checkpoint), score=0))
        with self.assertRaisesRegex(ValueError, 'aggregate'):
            evaluation.score(root)
        checkpoint.write_bytes(first_score)
        evaluation.score(root)
        read_count = len(self.target_reads)
        evaluation.report(root)
        forecast_count = len(list(root.glob('eval*/*.json')))
        self.assertEqual(forecast_count, 177 + 3)
        result = read(root / 'results.json')
        self.assertEqual(result['paired_scores'], 177)
        self.assertEqual(len(result['groups']), 9)
        self.assertEqual(len(result['cp10k_differences']), 27)
        self.assertEqual(len(result['truth_latent_variance']), 3)
        self.assertEqual(len((root / 'paired-scores.tsv').read_text().splitlines()), 178)
        summary = (root / 'summary.md').read_bytes()
        for name in ('eval2/eval3', 'v0.8.6-B-growth-cp10k', '旧口径', '严格口径', '训练种子', 'median_expm1_sum'):
            self.assertIn(name, summary.decode())
        self.cli('freeze', '--early-root', str(self.early))
        self.cli('generate')
        self.cli('score')
        self.cli('report')
        self.assertEqual(len(self.target_reads), read_count)
        self.assertEqual((root / 'summary.md').read_bytes(), summary)
        write_json(checkpoint, dict(read(checkpoint), score=0))
        with self.assertRaisesRegex(ValueError, 'modified'):
            evaluation.report(root)
        self.assertEqual(len(self.target_reads), read_count)


class PersistedPredictionChecks(unittest.TestCase):
    def test_validate_shape_order_sources_projection_and_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            old, new = work / 'old.h5ad', work / 'new.h5ad'
            panel, bars, rows = ['a', 'b'], np.array(['one', 'two']), np.arange(2)
            def write(path, x, idx=rows):
                write_transfer_h5ad(path, ExpressionTransfer(sparse.csr_matrix(x, dtype='f4'), idx, 2.),
                                    panel, bars, 'E9.5')
            write(old, [[1., 0.], [0., 2.]])
            exact = np.log1p(10000.)
            write(new, [[exact, 0.], [0., exact]])
            d = forecasts.inspect_h5ad(new, panel, bars, rows, 10000., expected_idx=rows, paired_archive=old)
            self.assertAlmostEqual(d['median_expm1_sum'], 10000., delta=.02)
            for args in [(panel[::-1], bars, rows), (panel, bars[::-1], rows), (panel, bars[:1], rows[:1])]:
                with self.assertRaises((ValueError, AssertionError)):
                    forecasts.inspect_h5ad(new, *args, 10000.)
            with self.assertRaisesRegex(ValueError, 'CP10K'):
                forecasts.inspect_h5ad(old, panel, bars, rows, 10000.)
            write(new, [[0., exact], [exact, 0.]])
            with self.assertRaises(AssertionError):
                forecasts.inspect_h5ad(new, panel, bars, rows, 10000., paired_archive=old)
            write(new, [[exact, 0.], [0., exact]], rows[::-1])
            with self.assertRaises(AssertionError):
                forecasts.inspect_h5ad(new, panel, bars, rows, 10000., paired_archive=old)
