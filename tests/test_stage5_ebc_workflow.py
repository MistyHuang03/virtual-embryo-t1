"""Small H5ADs for all 41 jobs, with every input under a temporary directory."""
from contextlib import ExitStack, nullcontext, redirect_stdout
from dataclasses import dataclass
from io import StringIO
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
from scipy import sparse
import torch

from embryo_dynamics import route6_model as r6
from embryo_dynamics import stage5_ebc as cli, stage5_ebc_protocol as design, stage5_ebc_score as report
from embryo_dynamics import stage5_v087_predictions as pred, stage5_v087_protocol as shared
from embryo_dynamics import stage5_v087_score as scoring
from embryo_dynamics.expression_transport import transfer_with_fixed_decoder, write_transfer_h5ad
from embryo_dynamics.metrics.__main__ import read_expression
from embryo_dynamics.metrics.t1 import aggregate
from embryo_dynamics.real_t1 import checksum, write_json
from embryo_dynamics.stage4 import read
from embryo_dynamics.stage5 import BATCHES, streams
from embryo_dynamics.stage5_v087_selection import B0, CP, FIELDS
from tests import test_stage5_v087_workflow as fixture


@dataclass
class Draw:
    z: torch.Tensor
    weight: torch.Tensor
    type_probs: torch.Tensor


def trajectory(model, source, times, *, seed, **kwargs):
    rng = np.random.default_rng(seed)
    z = source.z + model.train/100 + torch.from_numpy(rng.normal(size=source.z.shape)/10)
    weight = torch.tensor([.08, .27, .33, .32] if model.growth else [.25]*4)
    return {2: Draw(z, weight, torch.eye(2)[source.cell_type])}


class EbcWorkflow(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        code = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        early, history, controls, weights = [code/s for s in ('early', 'history', 'controls', 'weights')]
        self.output = code/'evaluation'
        self.output.mkdir()
        target = code/'observed.h5ad'
        for module, name, value in [(shared,'CODE',code), (shared,'STAGE3',weights), (shared,'HISTORY',history),
                (shared,'EVIDENCE',controls), (design,'STAGE3',weights), (design,'EARLY',early),
                (report,'HISTORY',history), (pred,'CODE',code), (scoring,'EVIDENCE',controls), (scoring,'TARGET',target)]:
            stack.enter_context(patch.object(module, name, value))
        self.plan = design.jobs(early)
        genes = fixture.Decoder.output_genes
        decoder = fixture.Decoder()
        rows = np.arange(4)
        bars = np.array(list('abcd'))
        x = sparse.csr_matrix(np.array([[.4,.5,.5],[.3,.5,.7],[.8,.2,.4],[.2,.5,.6]], dtype='f4'))
        z = np.arange(120, dtype='f8').reshape(4,30)/100
        source = SimpleNamespace(z=torch.from_numpy(z), cell_type=torch.tensor([0,1,1,0]), type_vocab=('a','b'),
                                 time=1, representation_id='toy')
        stage = SimpleNamespace(z=z, barcodes=bars, snapshot=lambda rows,vocab: source)
        stack.enter_context(patch.object(pred, 'source_data', return_value=(decoder,stage,rows,x,genes)))

        def model(train, growth):
            return SimpleNamespace(train=train, growth=growth, type_vocab=source.type_vocab, representation_id='toy')

        def load(path):
            train = int(path.stem.split('-')[1]) if path.stem.startswith('formal') else 17
            return model(train, path.stem.endswith('growth'))
        stack.enter_context(patch.object(pred, 'load_checkpoint', side_effect=load))
        stack.enter_context(patch.object(pred, 'predict', side_effect=trajectory))
        stack.enter_context(patch.object(r6, 'predict', side_effect=trajectory))
        self.loaded = []
        def branch(train, arm):
            self.loaded.append((train, arm))
            shift = (train/1000 if arm == 'zero' else train/500)*np.ones(30)
            calibration = r6.Calibration(('a',), np.array([shift]), shift/2, 1.05)
            return r6.CalibratedBranch(model(train, arm=='growth'), calibration, .5)
        stack.enter_context(patch.object(cli, 'registered_loader', side_effect=lambda *a: nullcontext(branch)))

        anchors = {k:(fixture.FLOOR[k],fixture.TOP[k]) for k in FIELDS[:-1]}
        for job in self.plan:
            if not job['archived']:
                continue
            path = code/job['archived']
            path.parent.mkdir(parents=True, exist_ok=True)
            if job['model']:
                infer, rr, rt = streams(job)
                draw = trajectory(load(Path(job['model'])), source, [2], seed=infer if job['train_seed'] else job['seed'])[2]
                transfer = transfer_with_fixed_decoder(decoder,x,z,draw.z.numpy(),draw.weight.numpy(),rr,rt)
                write_transfer_h5ad(path, transfer, genes, bars, 'E9.5')
                write_json(path.with_suffix('.json'), dict(ancestor_hash=pred.array_hash(transfer.source_indices)))
                raw = fixture.CANDIDATE
            else:
                obj = ad.AnnData(x.copy())
                raw = fixture.FLOOR
                if job['arm'] == 'pseudobulk_shift':
                    obj.X[0,0] = 88
                    raw = fixture.SHIFT
                obj.var_names = genes
                obj.obs['source_row'] = rows
                obj.obs['E9.5_source_barcode'] = bars
                obj.write_h5ad(path)
            for batch in BATCHES:
                folder = history/batch
                folder.mkdir(parents=True, exist_ok=True)
                write_json(folder/(job['id']+'.json'), dict(**job, batch=batch, seal=shared.HISTORICAL_SEAL,
                                                           **raw, **aggregate(raw, anchors)))
        truth = np.arange(36, dtype='f4').reshape(12,3)
        truth[2::4,0] = 99
        observed = ad.AnnData(sparse.csr_matrix(truth))
        observed.var_names = genes
        observed.write_h5ad(target)
        for i,b in enumerate(BATCHES):
            folder = controls/b
            folder.mkdir(parents=True)
            for n, offset in [('truth',0),('ceiling',2)]:
                np.save(folder/(n+'_rows.npy'), np.array([0,1])+4*i+offset)
            write_json(folder/'metrics.json', dict(raw=dict(copy_last=fixture.FLOOR, ceiling=fixture.TOP,
                                                          pseudobulk_shift=fixture.SHIFT)))
        self.opens = []
        def tiny_read(p, panel, row_file=None, **kwargs):
            if p == target:
                self.assertEqual(read(self.output/'target-access.json')['predictions_complete'], 41)
                self.assertEqual(len(read(self.output/'predictions-ready.json')['receipts']), 41)
                self.opens.append(p)
            return read_expression(p, panel, row_file)
        stack.enter_context(patch.object(scoring, 'read_expression', side_effect=tiny_read))
        stack.enter_context(patch.object(scoring.EncoderDecoder, 'load', return_value=decoder))
        stack.enter_context(patch.object(scoring, '_panel', return_value=genes))
        stack.enter_context(patch.object(scoring, 'T1Scorer', fixture.ScorerStub))
        test_log = 'Ran 1 test in 0.1s\n\nOK\n'
        stack.enter_context(patch.object(shared, 'regression_log',
                            side_effect=lambda root: (root/'pre-freeze-tests.log').write_text(test_log)))
        digest = checksum(target)
        quals = dict(gamma=.5, fits={j['calibration']:j['calibration'] for j in self.plan if j.get('calibration')})
        def evidence(early, root, **kwargs):
            return dict(jobs=design.jobs(early), file_hashes={j['archived']:checksum(code/j['archived'])
                        for j in self.plan if j['archived']}, target_sha256=digest, qualification=quals,
                        registered_source_sha256='fixture')
        stack.enter_context(patch.object(design, 'evidence', side_effect=evidence))
        stack.enter_context(redirect_stdout(StringIO()))
        self.command('freeze')

    def command(self, action):
        with patch.dict(os.environ), patch.object(cli.torch, 'get_num_interop_threads', return_value=1), \
                patch.object(cli.torch, 'set_num_threads'):
            cli.main([action, '--output', str(self.output)])

    def test_exact_matrix_interrupt_target_barrier_historical_reproduction_and_replay(self):
        root = self.output
        freeze = (root/'freeze.json').read_bytes()
        last = self.plan[-1]
        inspect = pred.inspect_h5ad
        def interrupted(path, *args, **kwargs):
            if self.loaded and self.loaded[-1] == (79, 'growth'):
                raise InterruptedError
            return inspect(path, *args, **kwargs)
        with patch.object(pred, 'inspect_h5ad', side_effect=interrupted), self.assertRaises(InterruptedError):
            cli.generate(root)
        with self.assertRaises(FileNotFoundError):
            cli.score(root)
        self.assertFalse((root/'target-access.json').exists())
        self.assertFalse(self.opens)
        cp = next(j for j in self.plan if j['arm'] == CP)
        bundle = pred.bundle(root, cp)
        original = (bundle/'receipt.json').read_bytes()
        cli.generate(root)
        self.assertEqual((bundle/'receipt.json').read_bytes(), original)
        self.assertEqual(len(list(root.glob('predictions/*/prediction.h5ad'))), 27)
        self.assertEqual(len(list(root.glob('predictions/*/receipt.json'))), 41)
        e = read(pred.bundle(root,last)/'receipt.json')
        self.assertNotEqual(e['latent_hash'], e['prior_latent_hash'])
        self.assertEqual(e['gamma'], .5)
        path = pred.forecast_path(root,last)
        data = path.read_bytes()
        path.write_bytes(data+b'tamper')
        with self.assertRaisesRegex(ValueError, 'Checksum'):
            cli.score(root)
        self.assertFalse(self.opens)
        self.assertFalse((root/'target-access.json').exists())
        path.write_bytes(data)
        publish = scoring.publish
        def stop(path, value):
            if path.name == last['id']+'.json' and path.parent.name == 'eval2':
                raise InterruptedError
            publish(path, value)
        with patch.object(scoring, 'publish', side_effect=stop), self.assertRaises(InterruptedError):
            cli.score(root)
        with self.assertRaises(FileNotFoundError):
            cli.report(root)
        first = root/'eval1'/(cp['id']+'.json')
        first_score = first.read_bytes()
        cli.score(root)
        self.assertEqual(first.read_bytes(), first_score)
        count = len(self.opens)
        result = cli.report(root)
        self.assertEqual(result['paired_scores'], 123)
        self.assertEqual(len(result['prediction_diagnostics']), 41)
        self.assertEqual(len(result['historical_reproduction']), 4)
        self.assertEqual(len(result['truth_latent_variance']), 3)
        self.assertEqual(len(result['cp10k_differences']), 27)
        self.assertEqual(len((root/'paired-scores.tsv').read_text().splitlines()), 124)
        self.assertEqual(set(result['selection']['differences_vs_benchmark']), set(design.ARMS.values()))
        self.assertEqual(result['selection']['benchmark'], B0)
        self.assertEqual(result['selection']['finalists'], [B0])
        for action in ('freeze', 'generate', 'score', 'report'):
            self.command(action)
        self.assertEqual(read(root/'results.json'), result)
        self.assertEqual(len(self.opens), count)
        self.assertEqual((root/'freeze.json').read_bytes(), freeze)
        self.assertTrue((root/'summary.md').read_text().endswith('本轮停在 E10.5。\n'))
