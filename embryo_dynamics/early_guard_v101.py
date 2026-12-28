"""Run an early-stage experiment with an explicit data whitelist and HDF5 open audit."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from virtual_embryo.runtime import single_thread_environment
single_thread_environment()
import h5py


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('module',choices=['precheck_v101','stage2_v101','stage3_v101'])
    parser.add_argument('args',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    data=Path(__file__).resolve().parents[1]/'data'
    allowed={data/'latents/manifest.json'}
    for name in ('E8.5','E9.5'):
        allowed.update((data/f'{name}_RNA.h5ad',data/'latents'/f'{name}_latents.npz'))
    accessed=set()
    blocked=set()
    def check(name):
        if not isinstance(name,(str,bytes,os.PathLike)):
            return
        path=Path(os.fsdecode(name))
        if (path.suffix not in ('.h5ad','.npz','.json') and 'data' not in path.parts):
            return
        path=path.resolve()
        if path.name.startswith(('E10.5','E12.5')) or (data in path.parents and path not in allowed):
            blocked.add(str(path))
            raise PermissionError(f'Outside registered early observations: {path}')
        if path in allowed:
            accessed.add(str(path))
    def audit(event,values):
        if event=='open':
            check(values[0])
    original=h5py.h5f.open
    def open_hdf5(name,*a,**kw):
        check(name)
        return original(name,*a,**kw)
    sys.addaudithook(audit)
    sys.argv=[args.module,*args.args]
    try:
        with patch.object(h5py.h5f,'open',open_hdf5):
            runpy.run_module('embryo_dynamics.'+args.module,run_name='__main__')
    finally:
        args.audit.write_text(json.dumps(dict(allowed=sorted(map(str,allowed)),accessed=sorted(accessed),
                                              blocked=sorted(blocked)),indent=2)+'\n')


if __name__=='__main__':
    main()
