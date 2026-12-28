"""Frozen early-only file and seed boundary for Route 4."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE / 'runs/v0.8.7-route4-precheck'
STAGE0 = CODE / 'runs/v0.8.1-stage0-diag-r3'
STAGES = ('E8.5', 'E9.5')
ARMS = ('zero', 'growth')
SHA = '0d10ce1bee2008cf8c37e3f80f31bfab6634f0774e267cf493798133aa799d7b'
THREADS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
EARLY_FILES = {CODE/'data/latents/manifest.json', STAGE0/'manifest.json'}
for name in STAGES:
    EARLY_FILES.update([CODE/f'data/{name}_RNA.h5ad', CODE/f'data/latents/{name}_latents.npz',
                        STAGE0/f'{name}_holdout_rows.npy'])


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def check_path(path):
    if re.search(r'E(?:10|12)[._]?5', str(path), flags=re.I):
        raise PermissionError(f'Future stage closed: {path}')
    if path.is_relative_to(CODE/'data') or path.is_relative_to(CODE/'runs'):
        if path not in EARLY_FILES and not path.is_relative_to(ROOT):
            raise PermissionError(f'Outside registered early inputs: {path}')


def isolate():
    for key in THREADS:
        os.environ[key] = '1'
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (bytes, str)):
            name = Path(os.fsdecode(args[0]))
            # Avoid resolving Python installation paths on every module import.
            if not name.is_absolute() or name.is_relative_to(CODE) or 'E10' in str(name) or 'E12' in str(name):
                check_path(name.resolve())
    sys.addaudithook(audit)


def registration():
    path = ROOT/'pre-registration.json'
    if digest(path) != SHA or (ROOT/'pre-registration.sha256').read_text().split()[0] != SHA:
        raise ValueError('Pre-registration digest mismatch')
    p = read(path)
    for name, value in p['fingerprints'].items():
        if digest(CODE/name) != value:
            raise ValueError(f'Changed registration input: {name}')
    seeds = p['seeds']
    assert {seeds['primary'], *seeds['auxiliary']}.isdisjoint(seeds['reserved_formal'])
    return p


def check_seed(seed):
    if seed not in (17, 23, 47):
        raise ValueError(f'Closed training seed: {seed}')
