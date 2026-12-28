from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from embryo_dynamics.real_t1 import checksum, write_json
from embryo_dynamics.stage4 import read
from embryo_dynamics import stage5_v087_protocol as protocol


class EarlyEvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.early = self.root / 'approved-followup'
        self.prior = self.root / 'old-task1'
        old = self.root / 'old-release'
        p = patch.object(protocol, 'STAGE3', old)
        p.start()
        self.addCleanup(p.stop)
        self.records = {n: dict(holdout_sha256=n + '-holdout') for n in protocol.EARLY_STAGES}
        self.weights = {}

        def put(path, obj):
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, obj)
        put(self.early / 'early-inputs.json', self.records)
        config = dict(drift='type_dissipative', latent_scale_mode='isotropic', seed=17)
        put(self.early / 'weight-selection.json', dict(config=config))
        controls = dict(model_id='synthetic-decoder', output_seed=17, predict_seed=17, score_seed=0, renormalize_target_sum=10000.,
                        holdout_hashes={k: v['holdout_sha256'] for k, v in self.records.items()},
                        copy=dict(de_score=0, de_direction=0, mmd_u=.1), truth_rate=.1)
        scores = dict(de_score=.2, de_direction=.1, mmd_u=.06, variogram=.004, nonzero_fraction=.11)
        css = dict(C=.01, C_residual=.02)
        flags = protocol.check_expression(scores, css, controls['copy'], controls['truth_rate'])
        expr = dict(scores=scores, checks=flags, css_controls=css, passed=True, median_expm1_sum=10000.,
                    source_indices_sha256='paired')
        task1 = self.prior / 'task1-verification.json'
        put(task1, {str(t): dict.fromkeys(protocol.TASK1, True) for t in protocol.TRAINS})
        put(self.early / 'task1-reference.json', dict(source=str(task1), sha256=checksum(task1)))
        put(self.prior / 'task1/controls.json', controls)
        seeds = {}
        for t in protocol.TRAINS:
            name = f'formal-{t}-growth'
            self.weights[name + '.pt'] = str(t)
            old_expr = dict(expr, checkpoint_sha256=str(t))
            put(self.prior / 'task1' / (name + '.json'), old_expr)
            put(old / f'expression-{t}' / (name + '.json'), old_expr)
            folder = self.early / 'release' / f'formal-{t}'
            expdir = self.early / f'expression-{t}'
            put(expdir / 'controls.json', controls)
            arms, checks = {}, {}
            for arm in protocol.BRANCHES:
                path = folder / arm
                latent = dict(variance_ratio=.85, cosines={str(i): .5 for i in range(11)},
                              passed=True, sw=1., copy_sw=2.)
                put(path / 'latent.json', dict(selected=latent))
                put(path / 'config.json', dict(config, seed=t))
                pt = path / 'dynamics.pt'
                pt.write_bytes(f'{t}/{arm}'.encode())
                digest = checksum(pt)
                arms[arm] = dict(latent=latent, checkpoint_sha256=digest)
                checks[arm] = dict(latent=True, passed=True, expression=flags, scores=scores)
                put(expdir / f'formal-{t}-{arm}.json', dict(expr, checkpoint_sha256=digest))
            put(folder / 'audit.json', dict(arms=arms))
            seeds[str(t)] = dict(arms=arms, early_checks=checks)
        put(self.early / 'model-audit.json', dict(seeds=seeds, all_six_passed=True))

    def verify(self):
        inputs = protocol.Inputs()
        protocol.early_evidence(inputs, self.early, self.records, self.weights, 'synthetic-decoder')
        return inputs.hashes

    def test_six_formal_weights_and_external_task1_evidence_fingerprinted(self):
        hashes = self.verify()
        self.assertEqual(len([k for k in hashes if k.endswith('dynamics.pt')]), 6)
        self.assertIn(protocol.key(self.prior / 'task1-verification.json'), hashes)
        path = self.early / 'release/formal-79/growth/dynamics.pt'
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Checksum'):
            self.verify()

    def test_reject_incomplete_or_false_aggregate_and_branch_flags(self):
        path = self.early / 'model-audit.json'
        original = path.read_bytes()
        for change in (lambda d: d.update(all_six_passed=False), lambda d: d['seeds'].pop('79'),
                       lambda d: d['seeds']['53']['early_checks']['growth'].update(latent=False),
                       lambda d: d['seeds']['31']['early_checks']['zero']['expression'].pop('DCS')):
            path.write_bytes(original)
            d = read(path)
            change(d)
            write_json(path, d)
            with self.assertRaises(ValueError):
                self.verify()

    def test_gate_values_even_when_flags_say_passed(self):
        m = read(self.early / 'release/formal-31/zero/latent.json')['selected']
        for k, v in [('variance_ratio', .84999), ('variance_ratio', 1.15001), ('sw', 2.), ('copy_sw', float('inf')),
                     ('cosines', dict(m['cosines'], **{'0': .49999})), ('cosines', {'one': 1.}),
                     ('min_cos', .6)]:
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                protocol.latent_gate(dict(m, **{k: v}))
        path = self.early / 'expression-53/formal-53-zero.json'
        expr = read(path)
        expr['scores']['nonzero_fraction'] = .13
        write_json(path, expr)
        with self.assertRaisesRegex(ValueError, 'expression gate'):
            self.verify()

    def test_independent_protocol_can_reference_the_same_pinned_task1(self):
        (self.early / 'early-inputs.json').unlink()
        write_json(self.early / 'protocol.json', dict(early_inputs=self.records))
        (self.early / 'task1-reference.json').unlink()
        shared = self.prior / 'task1-verification.json'
        with patch.object(protocol, 'SHARED_TASK1', shared), patch.object(protocol, 'SHARED_TASK1_SHA256',
                                                                         checksum(shared)):
            self.assertIn(protocol.key(shared), self.verify())
            shared.write_bytes(shared.read_bytes() + b' ')
            with self.assertRaisesRegex(ValueError, 'Checksum'):
                self.verify()

    def test_wrong_expression_fingerprint_and_task1_reference(self):
        p = self.early / 'expression-79/formal-79-growth.json'
        old = p.read_bytes()
        write_json(p, dict(read(p), checkpoint_sha256='wrong'))
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            self.verify()
        p.write_bytes(old)
        p = self.prior / 'task1-verification.json'
        p.write_bytes(p.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'Checksum'):
            self.verify()


class FreezeRestartTests(unittest.TestCase):
    def test_log_suite_command_and_failed_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for output, code, passed in [(b'Ran 3 tests in 0.1s\n\nOK\n', 0, True),
                                         (b'Ran 3 tests in 0.1s\n\nFAILED\n', 0, False),
                                         (b'Ran 3 tests in 0.1s\n\nOK\n', 1, False)]:
                def finish(cmd, **kwargs):
                    self.assertEqual(cmd[-6:], ['-m', 'unittest', 'discover', '-s', 'tests', '-v'])
                    self.assertEqual(kwargs['cwd'], protocol.CODE)
                    kwargs['stdout'].write(output)
                    return type('Status', (), dict(returncode=code))
                with patch.object(protocol.subprocess, 'run', finish):
                    if passed:
                        protocol.regression_log(root)
                    else:
                        with self.assertRaises(ValueError):
                            protocol.regression_log(root)

    def test_interrupted_seal_rechecks_evidence_and_never_switches_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            early = root / 'custom'
            inp = root.parent / (root.name + '-weight')
            self.addCleanup(inp.unlink, missing_ok=True)
            inp.write_bytes(b'weight')
            def evidence(chosen):
                return dict(jobs=protocol.jobs(chosen), target_sha256='unused',
                            file_hashes={str(inp): checksum(inp)})
            def suite(dest):
                (dest / 'pre-freeze-tests.log').write_text('Ran 2 tests in 0.1s\n\nOK\n')
            def interrupt(path, record):
                if path.name == 'seal.json':
                    raise InterruptedError
                publish(path, record)
            publish = protocol.publish_seal_record
            with patch.object(protocol, 'evidence', evidence), patch.object(protocol, 'regression_log', suite), \
                    patch.object(protocol, 'code_paths', return_value=[]):
                with patch.object(protocol, 'publish_seal_record', interrupt), self.assertRaises(InterruptedError):
                    protocol.freeze(root, early)
                before = (root / 'freeze.json').read_bytes()
                inp.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'Interrupted'):
                    protocol.freeze(root)
                inp.write_bytes(b'weight')
                f, seal = protocol.freeze(root)
                self.assertEqual((root / 'freeze.json').read_bytes(), before)
                self.assertEqual(protocol.locked(root, early), (f, seal))
                with self.assertRaisesRegex(ValueError, 'Early root'):
                    protocol.locked(root, root / 'other')
                inp.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'evidence changed'):
                    protocol.locked(root)
                inp.write_bytes(b'weight')
                (root / 'pre-freeze-tests.log').write_text('Ran 1 test in 0s\n\nOK\n')
                with self.assertRaisesRegex(ValueError, 'Checksum'):
                    protocol.locked(root)

    def test_refuse_foreign_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'target-access.json').touch()
            with self.assertRaisesRegex(ValueError, 'already contains'):
                protocol.freeze(root)


class ArchiveEvidenceTests(unittest.TestCase):
    def test_hash_chain_and_disjoint_halves_without_a_target_file(self):
        from contextlib import ExitStack
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            code = Path(tmp).resolve()
            evidence = code / 'baseline'
            history = code / 'old-eval'
            s0, s3, early = (code / n for n in ('stage0', 'old-models', 'new-models'))
            for name, value in dict(CODE=code, HISTORY=history, EVIDENCE=evidence, STAGE3=s3, STAGE0=s0,
                                    SOURCE_ROWS=code / 'source.npy', PANEL=code / 'genes.txt').items():
                stack.enter_context(patch.object(protocol, name, value))
            history.mkdir()
            (code / 'encoder_decoder_v1/model').mkdir(parents=True)
            plan = protocol.jobs(early)
            hashes, receipt_hashes, old_jobs = {}, {}, []
            def put(path, data, json=False):
                path.parent.mkdir(parents=True, exist_ok=True)
                if json:
                    write_json(path, data)
                else:
                    path.write_bytes(data)
                hashes[protocol.key(path)] = checksum(path)
            for j in plan:
                if not j['archived']:
                    continue
                path = code / j['archived']
                put(path, j['id'].encode())
                prior = {k: j[k] for k in ('id', 'arm', 'train_seed', 'seed', 'archived')}
                prior['model'] = None
                if j['model']:
                    prior.update(model=Path(j['model']).name, archived=None)
                old_jobs.append(prior)
            models = []
            for name in ['3A-final-zero.pt', *(f'formal-{t}-growth.pt' for t in protocol.TRAINS)]:
                path = s3 / 'release' / name
                put(path, name.encode())
                models.append(dict(file=name, sha256=checksum(path)))
            put(s3 / 'release/manifest.json', dict(models=models), json=True)
            for name in ('stage5.py', 'stage5_score.py', 'stage5_selection.py', 'metrics/t1.py', 'metrics/__main__.py'):
                put(code / 'embryo_dynamics' / name, b'# synthetic')
            put(protocol.PANEL, b'gene')
            put(protocol.SOURCE_ROWS, b'rows')
            stages = {}
            for n in protocol.EARLY_STAGES:
                stages[n] = dict(split_counts=dict(train=4, validation=2, test=2))
                for path in [code / 'data' / (n + '_RNA.h5ad'), code / 'data/latents' / (n + '_latents.npz'),
                             s0 / (n + '_holdout_rows.npy')]:
                    put(path, n.encode())
            put(s0 / 'manifest.json', dict(inputs=stages, decoder_id='synthetic-decoder'), json=True)
            for i, b in enumerate(protocol.BATCHES):
                put(evidence / b / 'metrics.json', {}, json=True)
                for k, side in enumerate(('truth', 'ceiling')):
                    path = evidence / b / (side + '_rows.npy')
                    np.save(path, np.arange(1249) + (2*i + k)*1249)
                    hashes[protocol.key(path)] = checksum(path)
            # Even a trusted upstream manifest must describe six disjoint cell sets.
            def seal_history():
                frozen = history / 'freeze.json'
                write_json(frozen, dict(file_hashes=hashes, jobs=old_jobs, target_sha256='never-opened'))
                seal = checksum(frozen)
                write_json(history / 'seal.json', dict(sha256=seal))
                for j, prior in zip([j for j in plan if j['archived']], old_jobs):
                    if j['model']:
                        path = code / j['archived']
                        proof = path.with_suffix('.json')
                        write_json(proof, dict(job=prior, seal=seal, sha256=checksum(path),
                                               inference_seed=protocol.streams(j)[0]))
                        receipt_hashes[j['id']] = checksum(proof)
                return seal, protocol.fingerprint(receipt_hashes)
            stack.enter_context(patch.object(protocol, 'early_evidence'))
            seal, receipts = seal_history()
            with patch.object(protocol, 'HISTORICAL_SEAL', seal), patch.object(protocol, 'HISTORICAL_RECEIPTS', receipts):
                verified = protocol.evidence(early)
                self.assertEqual(len(verified['jobs']), 59)
                for p in (history / 'predictions').glob('*.json'):
                    obj = read(p)
                    obj['ess'] = 1.
                    write_json(p, obj)
                    break
                with self.assertRaisesRegex(ValueError, 'Historical prediction receipts'):
                    protocol.evidence(early)
            p = evidence / 'eval3/ceiling_rows.npy'
            np.save(p, np.arange(1249))
            hashes[protocol.key(p)] = checksum(p)
            seal, receipts = seal_history()
            with patch.object(protocol, 'HISTORICAL_SEAL', seal), patch.object(protocol, 'HISTORICAL_RECEIPTS', receipts):
                with self.assertRaisesRegex(ValueError, 'Overlapping'):
                    protocol.evidence(early)
