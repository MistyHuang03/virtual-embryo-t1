"""Registered inputs, process boundaries and content seals for the Route5 early experiment."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE / 'runs/v0.8.7-route5-affine'
STAGE0 = CODE / 'runs/v0.8.1-stage0-diag-r3'
TRIGGER = CODE / 'runs/v0.8.7-route4-precheck/decision.json'
STAGES = ('E8.5', 'E9.5')
ARMS = ('zero', 'growth')
SHA = '7f59e3817dbbe524f91540be9aa2e9659630ee29aea975c462bf389bb296ce4a'
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def record(path, value):
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    with path.open('x') as out:
        out.write(content)


def latent_path(stage):
    if stage not in STAGES:
        raise ValueError('Closed stage')
    return CODE / f'data/latents/{stage}_latents.npz'


def allowed_files(phase):
    files = {TRIGGER, *(latent_path(s) for s in STAGES)}
    if phase in ('screen', 'replay'):
        files.update([CODE/'data/latents/manifest.json', STAGE0/'manifest.json'])
        for s in STAGES:
            files.update([CODE/f'data/{s}_RNA.h5ad', STAGE0/f'{s}_holdout_rows.npy'])
    return files


def isolate(phase):
    for key in THREADS:
        os.environ[key] = '1'
    allowed = allowed_files(phase)
    blocked = re.compile(r'E(?:10|12)[._]?5', re.I)

    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0]))
        if not path.is_absolute() or path.is_relative_to(CODE) or blocked.search(str(path)):
            path = path.resolve()
            if blocked.search(str(path)) or ((path.is_relative_to(CODE/'data') or path.is_relative_to(CODE/'runs'))
                    and not path.is_relative_to(ROOT) and path not in allowed):
                raise PermissionError(f'Outside registered {phase} inputs: {path}')
    sys.addaudithook(audit)


def registered():
    path = ROOT/'pre-registration.json'
    if digest(path) != SHA or (ROOT/'pre-registration.sha256').read_text().split()[0] != SHA:
        raise ValueError('Pre-registration seal mismatch')
    p = read(path)
    if digest(TRIGGER) != p['activation']['sha256']:
        raise ValueError('Route4 decision changed')
    trigger = read(TRIGGER)
    if (trigger['status'] != 'S4-Fail' or trigger['primary_tested'] <= 0 or trigger['primary_passed']
            or trigger['formal_seeds_run'] or trigger['future_stages_opened']):
        raise ValueError('Route5 activation conditions failed')
    return p


def expected_input(path, p):
    if digest(path) != p['inputs'][str(path.relative_to(CODE))]:
        raise ValueError(f'Input fingerprint changed: {path}')


def sources():
    modules = [*sorted((CODE/'embryo_dynamics').glob('route5*.py')), *sorted((CODE/'tests').glob('test_route5*.py'))]
    modules.extend(CODE/'embryo_dynamics'/name for name in ('stage1.py', 'stage2.py', 'stage3.py',
        'stage3_expression.py', 'expression_transport.py', 'real_t1.py', 'diagnostics_early.py',
        'contracts.py', 'evaluate.py', 'metrics/t1.py'))
    modules.extend(CODE/'encoder_decoder_v1'/name for name in ('encoder_decoder.py', 'model/model.npz',
        'model/metadata.json', 'model/selected_genes.txt', 'model/output_genes.txt'))
    return {str(path.relative_to(CODE)): digest(path) for path in modules}


def verify_lock():
    lock = read(ROOT/'config-lock.json')
    if lock['registration'] != SHA or lock['sources'] != sources():
        raise ValueError('Source or registration changed after training lock')
    for file, sha in lock['artifacts'].items():
        if digest(ROOT/file) != sha:
            raise ValueError(f'Training artifact changed: {file}')
    return lock
