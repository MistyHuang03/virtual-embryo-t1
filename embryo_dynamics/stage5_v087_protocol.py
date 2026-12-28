"""Fixed candidate matrix, early evidence checks and the pre-target seal."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

from .metrics.t1 import T1_WEIGHTS, UPSTREAM_REVISION
from .real_t1 import CODE, checksum, write_json
from .stage1 import STAGE0
from .stage3_expression import check_expression
from .stage4 import STAGE3, read, verify
from .stage5 import BATCHES, EVIDENCE, PANEL, SOURCE_ROWS, now, streams
from .stage5_selection import BOUNDS, CROSS_ROUTE_MARGIN, ROUTE2_MARGIN
from .stage5_v087_selection import B0, CP, PUBLISHED, REFERENCE

EARLY = CODE / 'runs/v0.8.7-stage3-v2'
HISTORY = CODE / 'runs/v0.9.0-eval'
SHARED_TASK1 = CODE / 'runs/v0.8.7-stage3/task1-verification.json'
SHARED_TASK1_SHA256 = '70ef7ab6ee38076e1c458934d194fea5808ac37c0cc431f75eda33e89887c199'
HISTORICAL_SEAL = '77e5e1a33aa29b70a1093383d9e452419fb484b6286e3429365baaafb8d38d46'
# The historical freeze predates these outputs. Pin the twelve subsequently published receipts as well.
HISTORICAL_RECEIPTS = '078455be3b4214f8ec3fd8dbd41d4dcfb863b9fd9ad9e4ce37e931f3a585b0ac'
TRAINS = (31, 53, 79)
OUTPUTS = (17, 29, 43)
BRANCHES = ('zero', 'growth')
EARLY_STAGES = ('E8.5', 'E9.5')
CP10K = 10000.
COS_MIN = .50
TASK1 = {'checkpoint', 'paired_sources', 'paired_controls', 'same_detection_rate', 'six_expression_gates', 'cp10k'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(record):
    encoded = json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def key(path):
    return os.path.relpath(path.resolve(), CODE.resolve())


def forecast_job(arm, train=None, seed=None, model=None, archive=None, alpha=None, cp=None):
    name = arm + (f'-t{train}' if train else '') + (f'-s{seed}' if seed else '')
    if archive == 'historical':
        archive = HISTORY / 'predictions' / (name + '.h5ad')
    return dict(id=name, arm=arm, train_seed=train, seed=seed, model=key(model) if model else None,
                archived=key(archive) if archive else None, extrapolate_alpha=alpha,
                renormalize_target_sum=cp)


def comparison_jobs():
    plan = []

    for arm in ('copy_last', 'pseudobulk_shift'):
        plan.append(forecast_job(arm, archive=EVIDENCE / 'predictions' / (arm + '.h5ad')))
    for t in TRAINS:
        old = STAGE3 / 'release' / f'formal-{t}-growth.pt'
        for s in OUTPUTS:
            plan.append(forecast_job(B0, t, s, old, 'historical', 1.))
    for s in OUTPUTS:
        plan.append(forecast_job(REFERENCE, seed=s, model=STAGE3 / 'release/3A-final-zero.pt', archive='historical'))
    for t in TRAINS:
        for s in OUTPUTS:
            plan.append(forecast_job(CP, t, s, STAGE3 / 'release' / f'formal-{t}-growth.pt', alpha=1., cp=CP10K))
    return plan


def jobs(early_root=EARLY):
    plan = comparison_jobs()
    for alpha, suffix in [(1., '100'), (.75, '075')]:
        for branch in BRANCHES:
            for t in TRAINS:
                model = early_root / 'release' / f'formal-{t}' / branch / 'dynamics.pt'
                for s in OUTPUTS:
                    plan.append(forecast_job(f'Route2-B-iso-{branch}-a{suffix}', t, s, model, alpha=alpha, cp=CP10K))
    return plan


class Inputs:
    """Hash only specifically enumerated early inputs, source files and historical artifacts."""
    def __init__(self, *, extra_data_files=()):
        self.hashes = {}
        self.extra_data_files = set(extra_data_files)

    def add(self, path, expected=None):
        require(not path.resolve().is_relative_to((CODE / 'data').resolve())
                or path.resolve() in self.extra_data_files or path.resolve().name in {'E8.5_RNA.h5ad', 'E9.5_RNA.h5ad',
                                           'E8.5_latents.npz', 'E9.5_latents.npz'},
                f'Unexpected pre-target data input {path}')
        k = key(path)
        if k not in self.hashes:
            self.hashes[k] = checksum(path)
        if expected is not None:
            require(self.hashes[k] == expected, f'Checksum mismatch: {path}')
        return self.hashes[k]

    def json(self, path, expected=None):
        self.add(path, expected)
        return read(path)


def passed_flags(record, names):
    return set(record) == set(names) and all(v is True for v in record.values())


def latent_gate(m):
    cos = list(m['cosines'].values())
    require(len(cos) == 11 and np.isfinite(cos).all() and min(cos) >= COS_MIN
            and max(cos) <= 1.000001 and m.get('min_cos', min(cos)) == min(cos)
            and .85 <= m['variance_ratio'] <= 1.15 and 0 <= m['sw'] < m['copy_sw']
            and np.isfinite(m['copy_sw']) and m['passed'] is True, 'Formal latent gate failed')


def expression_gate(expr, controls, weight_hash):
    flags = check_expression(expr['scores'], expr['css_controls'], controls['copy'], controls['truth_rate'])
    require(np.isfinite(list(expr['scores'].values())).all()
            and np.isfinite(list(expr['css_controls'].values())).all()
            and expr['checkpoint_sha256'] == weight_hash and expr['passed'] is True
            and passed_flags(expr['checks'], flags) and all(flags.values())
            and abs(expr['median_expm1_sum'] - CP10K) < 1., 'Formal expression gate or checkpoint mismatch')


def controls_for(inputs, folder, early, decoder_id):
    controls = inputs.json(folder / 'controls.json')
    require((controls['predict_seed'], controls['output_seed'], controls['score_seed'],
             controls['renormalize_target_sum']) == (17, 17, 0, CP10K)
            and controls['model_id'] == decoder_id
            and controls['holdout_hashes'] == {n: early[n]['holdout_sha256'] for n in EARLY_STAGES},
            'Wrong early expression controls')
    return controls


def task1_evidence(inputs, root, early, old_weights, decoder_id):
    task1 = root / 'task1-verification.json'
    ref_path = root / 'task1-reference.json'
    if ref_path.exists():
        ref = inputs.json(ref_path)
        task1 = Path(ref['source'])
        require(task1.name == 'task1-verification.json', 'Invalid task 1 reference')
        inputs.add(task1, ref['sha256'])
    elif not task1.exists():
        # Task 1 is the identical archived-weight regression for every approved early root.
        task1 = SHARED_TASK1
        inputs.add(task1, SHARED_TASK1_SHA256)
    acceptance = inputs.json(task1)
    require(set(acceptance) == {str(t) for t in TRAINS} and
            all(passed_flags(v, TASK1) for v in acceptance.values()), 'Incomplete task 1 acceptance')
    task1_folder = task1.parent / 'task1'
    controls = controls_for(inputs, task1_folder, early, decoder_id)
    for t in TRAINS:
        name = f'formal-{t}-growth'
        expr = inputs.json(task1_folder / (name + '.json'))
        old = inputs.json(STAGE3 / f'expression-{t}' / (name + '.json'))
        expression_gate(expr, controls, old_weights[name + '.pt'])
        require(expr['source_indices_sha256'] == old['source_indices_sha256']
                and expr['css_controls'] == old['css_controls']
                and expr['scores']['nonzero_fraction'] == old['scores']['nonzero_fraction'],
                'Task 1 historical controls differ')


def early_evidence(inputs, root, early, old_weights, decoder_id):
    early_file = root / 'early-inputs.json'
    if early_file.exists():
        records = inputs.json(early_file)
    else:
        # source_type_trial stores the same early split fingerprints in its run protocol.
        records = inputs.json(root / 'protocol.json')['early_inputs']
    require(records == early, 'Different early split')
    task1_evidence(inputs, root, early, old_weights, decoder_id)

    audit = inputs.json(root / 'model-audit.json')
    require(audit['all_six_passed'] is True and set(audit['seeds']) == {str(t) for t in TRAINS},
            'Six formal early passes required')
    config = inputs.json(root / 'weight-selection.json')['config']
    require(config and config['drift'] == 'type_dissipative' and config['latent_scale_mode'] == 'isotropic',
            'Missing locked isotropic configuration')
    for t in TRAINS:
        seed = audit['seeds'][str(t)]
        folder = root / 'release' / f'formal-{t}'
        detail = inputs.json(folder / 'audit.json')
        require(detail == {k: v for k, v in seed.items() if k != 'early_checks'}
                and set(seed['early_checks']) == set(BRANCHES), 'Formal audit mismatch')
        expr_dir = root / f'expression-{t}'
        controls = controls_for(inputs, expr_dir, early, decoder_id)
        for arm in BRANCHES:
            branch = seed['arms'][arm]
            m = inputs.json(folder / arm / 'latent.json')['selected']
            require(branch['latent'] == m, 'Wrong latent evidence')
            latent_gate(m)
            digest = inputs.add(folder / arm / 'dynamics.pt', branch['checkpoint_sha256'])
            require(inputs.json(folder / arm / 'config.json') == dict(config, seed=t), 'Formal config mismatch')
            expr = inputs.json(expr_dir / f'formal-{t}-{arm}.json')
            expression_gate(expr, controls, digest)
            checks = seed['early_checks'][arm]
            require(checks['latent'] is True and checks['passed'] is True and
                    passed_flags(checks['expression'], expr['checks']) and checks['scores'] == expr['scores'],
                    'Formal early_checks mismatch')


def code_paths():
    return sorted({*(CODE / 'embryo_dynamics').rglob('*.py'), *(CODE / 'encoder_decoder_v1').glob('*.py'),
                   *(CODE / 'tests').glob('test*.py')})


def comparison_evidence(inputs, plan, *, extra_models=()):
    hist = inputs.json(HISTORY / 'freeze.json', HISTORICAL_SEAL)
    require(inputs.json(HISTORY / 'seal.json')['sha256'] == HISTORICAL_SEAL, 'Unknown historical seal')
    old = hist['file_hashes']
    def archived(path):
        return inputs.add(path, old[key(path)])

    prior_jobs = {j['id']: j for j in hist['jobs']}
    receipt_hashes = {}
    for j in plan:
        if j['archived']:
            path = CODE / j['archived']
            prior = prior_jobs[j['id']]
            if prior['archived']:
                require(prior['archived'] == j['archived'], 'Wrong archived baseline')
                archived(path)
            else:
                proof = path.with_suffix('.json')
                record = inputs.json(proof)
                receipt_hashes[j['id']] = inputs.hashes[key(proof)]
                require(record['job'] == prior and record['seal'] == HISTORICAL_SEAL
                        and prior['model'] == Path(j['model']).name
                        and record['inference_seed'] == streams(j)[0], 'Wrong archived forecast receipt')
                inputs.add(path, record['sha256'])
    require(fingerprint(receipt_hashes) == HISTORICAL_RECEIPTS, 'Historical prediction receipts changed')
    archived(STAGE3 / 'release/manifest.json')
    models = {r['file']: r['sha256'] for r in read(STAGE3 / 'release/manifest.json')['models']}
    for name in ['3A-final-zero.pt', *(f'formal-{t}-growth.pt' for t in TRAINS), *extra_models]:
        path = STAGE3 / 'release' / name
        archived(path)
        inputs.add(path, models[name])
    for path in (CODE / 'encoder_decoder_v1/model').iterdir():
        if path.is_file():
            archived(path)
    for path in code_paths():
        inputs.add(path)
        # The release step changes only the package version after the paired scores are verified.
        # Check all other bytes of the version module against the pre-release seal on replay.
        if path == CODE / 'embryo_dynamics/__init__.py':
            value = path.read_bytes()
            before_release = b'__version__ = "0.8.6"'
            after_release = b'__version__ = "0.8.7"'
            if value.count(after_release) == 1 and before_release not in value:
                inputs.hashes[key(path)] = sha256(value.replace(after_release, before_release, 1)).hexdigest()
    for name in ('stage5.py', 'stage5_score.py', 'stage5_selection.py', 'metrics/t1.py', 'metrics/__main__.py'):
        archived(CODE / 'embryo_dynamics' / name)
    archived(PANEL)
    archived(SOURCE_ROWS)
    archived(STAGE0 / 'manifest.json')
    early = {}
    manifest = read(STAGE0 / 'manifest.json')
    for n in EARLY_STAGES:
        meta = manifest['inputs'][n]
        archived(CODE / 'data' / (n + '_RNA.h5ad'))
        early[n] = dict(latents_sha256=archived(CODE / 'data/latents' / (n + '_latents.npz')),
                        holdout_sha256=archived(STAGE0 / (n + '_holdout_rows.npy')),
                        n_train=meta['split_counts']['train'],
                        n_holdout=meta['split_counts']['validation'] + meta['split_counts']['test'])
    slices = []
    for b in BATCHES:
        inputs.add(EVIDENCE / b / 'metrics.json')
        for side in ('truth', 'ceiling'):
            path = EVIDENCE / b / (side + '_rows.npy')
            archived(path)
            rows = np.load(path, allow_pickle=False)
            require(rows.shape == (1249,) and rows.dtype.kind in 'iu' and rows.min() >= 0, 'Invalid working rows')
            slices.append(rows)
    require(np.unique(np.concatenate(slices)).size == 7494, 'Overlapping target slices')
    return early, models, manifest['decoder_id'], hist['target_sha256']


def evidence(early_root):
    inputs = Inputs()
    plan = jobs(early_root)
    early, models, decoder_id, target_sha = comparison_evidence(inputs, plan)
    if early_root == EARLY:
        inputs.add(early_root / 'protocol.json')
        screen = inputs.json(early_root / 'lr-selection.json')['selected']
        config = inputs.json(early_root / 'weight-selection.json')['config']
        require(config['freeze_dissipative_factor'] is True and screen['eligible'] is True
                and config['learning_rate'] == screen['lr'] and config['sinkhorn_epsilon'] == screen['epsilon'],
                'Formal configuration differs from the accepted early screen')
    early_evidence(inputs, early_root, early, models, decoder_id)
    return dict(file_hashes=inputs.hashes, target_sha256=target_sha, jobs=plan)


def protocol(early_root):
    return dict(release='0.8.7', stage=5, early_root=key(early_root), groups=9, predictions=59, paired_scores=177,
                source_count=1706, gene_count=32285, target_per_half=1249, early_min_cos=COS_MIN,
                batches=list(BATCHES), scorer_seed=0, scoring_revision=UPSTREAM_REVISION, weights=T1_WEIGHTS,
                relative_bounds=PUBLISHED, historical_bounds=BOUNDS, route2_tie=ROUTE2_MARGIN,
                cross_route_tie=CROSS_ROUTE_MARGIN, historical_seal=HISTORICAL_SEAL, benchmark=B0,
                benchmark_rule='Eligible CP10K must strictly improve eval23 and win on overall score then lower MMD2.',
                finalist_rule='B* plus eligible new arms strictly improving eval23 over B*.',
                aggregation='Per-forecast t1.aggregate, within-batch seed means, then equally weighted batches.',
                round_disclosure='Second refinement after the v0.8.6 attribution and eval1 review.')


def regression_log(root):
    path = root / 'pre-freeze-tests.log'
    with tempfile.TemporaryDirectory(dir=root, prefix='.stage5-tmp-') as tmp:
        log = Path(tmp) / 'log'
        with log.open('wb') as fp:
            proc = subprocess.run([sys.executable, '-B', '-u', '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                                  cwd=CODE, stdout=fp, stderr=subprocess.STDOUT)
        log.replace(path)
    require(proc.returncode == 0, f'Pre-freeze suite failed. See {path}')
    check_log(path)


def publish_seal_record(path, value):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix='.stage5-tmp-') as tmp:
        staged = Path(tmp) / 'record'
        write_json(staged, value)
        os.link(staged, path)


def check_log(path):
    require(re.search(r'^Ran [1-9]\d* tests? in [^\n]+\n\s*OK\s*\Z', path.read_text(), re.M),
            'Missing complete successful unittest log')


def verify_design(root, early_root, protocol, jobs, evidence):
    digest = verify(root / 'freeze.json', read(root / 'seal.json')['sha256'])
    f = read(root / 'freeze.json')
    early = (CODE / f['early_root']).resolve()
    require(early_root is None or early_root.resolve() == early, 'Early root differs from seal')
    design = protocol(early)
    require(all(f[k] == v for k, v in design.items()) and f['jobs'] == jobs(early), 'Wrong frozen design')
    verify(root / 'pre-freeze-tests.log', f['pre_freeze_tests_sha256'])
    current = evidence(early)
    require(all(f[k] == v for k, v in current.items()), 'Frozen evidence changed')
    return f, digest


def locked(root, early_root=None):
    return verify_design(root, early_root, protocol, jobs, evidence)


def seal_design(root, early_root, default_early, protocol, evidence, locked, *, artifacts=()):
    if (root / 'seal.json').exists():
        return locked(root, early_root)
    require(all(p.name.startswith('.stage5-tmp-') or p.name in {'pre-freeze-tests.log', 'freeze.json', *artifacts}
                for p in root.iterdir()), 'Unsealed output directory already contains evaluation artifacts')
    lock = root / 'freeze.json'
    prior = read(lock) if lock.exists() else None
    early = (early_root or (CODE / prior['early_root'] if prior else default_early)).resolve()
    if prior is None:
        tested = {key(p): checksum(p) for p in code_paths()}
        regression_log(root)
    log = root / 'pre-freeze-tests.log'
    check_log(log)
    f = dict(**protocol(early), **evidence(early), pre_freeze_tests_sha256=checksum(log),
             sealed_utc=prior['sealed_utc'] if prior else now())
    if prior is None:
        require(tested == {key(p): f['file_hashes'][key(p)] for p in code_paths()},
                'Sealed source differs from the pre-freeze test suite')
        publish_seal_record(lock, f)
    else:
        require(prior == f, 'Interrupted freeze differs from the current evidence')
    digest = checksum(lock)
    publish_seal_record(root / 'seal.json', dict(sha256=digest, written_utc=now()))
    return f, digest


def freeze(root, early_root=None):
    return seal_design(root, early_root, EARLY, protocol, evidence, locked)
