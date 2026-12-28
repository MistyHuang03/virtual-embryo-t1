"""Preserve and load the exact registered early source tree alongside the later evaluation code."""
from contextlib import contextmanager
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

from .real_t1 import CODE, checksum
from .stage4 import read, verify
from .stage5_ebc_qualification import REGISTRATION
from .stage5_v087_protocol import require

ARCHIVE = 'route6-registered-source.tar.gz'


def check_archive(archive, expected, dest=None):
    seen = set()
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            name = member.name
            require(name in expected and name not in seen and member.isfile() and
                    not Path(name).is_absolute() and '..' not in Path(name).parts,
                    'Unexpected registered source member')
            data = tar.extractfile(member).read()
            require(hashlib.sha256(data).hexdigest() == expected[name], f'Registered source mismatch: {name}')
            if dest is not None:
                path = dest/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            seen.add(name)
    require(seen == set(expected), 'Incomplete registered Route6 source snapshot')


def snapshot(root, early, *, create=False):
    registration = early/'registration.json'
    verify(registration, REGISTRATION)
    expected = read(registration)['code']
    dest = root/ARCHIVE
    if create and not dest.exists():
        # A coordinator may store the original source bundle alongside its registration.
        # The local handoff in /private/tmp contains those same individually authenticated bytes.
        candidates = [early/ARCHIVE, Path('/private/tmp')/f'stage5-ebc-source-{REGISTRATION}.tar.gz']
        source = next((p for p in candidates if p.is_file()), None)
        with tempfile.TemporaryDirectory(dir=root, prefix='.stage5-tmp-') as tmp:
            staged = Path(tmp)/ARCHIVE
            if source is not None:
                shutil.copyfile(source, staged)
            else:
                with tarfile.open(staged, 'w:gz') as archive:
                    for name, digest in expected.items():
                        path = CODE/name
                        require(path.is_file() and checksum(path) == digest,
                                f'Missing original source {name}. Expected the registered snapshot at {candidates}')
                        archive.add(path, arcname=name, recursive=False)
            check_archive(staged, expected)
            os.link(staged, dest)
    else:
        check_archive(dest, expected)
    return checksum(dest)


@contextmanager
def registered_loader(root, early, frozen_sha):
    archive = root/ARCHIVE
    verify(archive, frozen_sha)
    verify(early/'registration.json', REGISTRATION)
    # The original registration checks the entire Python tree, including contemporary stage-5 code.
    # Run its public loader in that exact tree, then pass the ordered source snapshot to its forecast.
    with tempfile.TemporaryDirectory(prefix='ebc-registered-') as tmp:
        history = Path(tmp)
        check_archive(archive, read(early/'registration.json')['code'], history)
        runs = history/'runs'
        runs.mkdir()
        (runs/'v0.8.7-route6-calibration').symlink_to(early, target_is_directory=True)
        package = '_registered_route6'
        spec = importlib.util.spec_from_file_location(package, history/'embryo_dynamics/__init__.py')
        module = importlib.util.module_from_spec(spec)
        require(package not in sys.modules, 'Registered Route6 loader already active')
        sys.modules[package] = module
        try:
            spec.loader.exec_module(module)
            run = importlib.import_module(package+'.route6_run')
            yield run.qualified_branch
        finally:
            for name in tuple(sys.modules):
                if name == package or name.startswith(package+'.'):
                    del sys.modules[name]
