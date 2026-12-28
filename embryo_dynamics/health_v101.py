"""Audit both predicted type mass and source-type weight on E9.5 before any candidate is sealed."""
import argparse
from pathlib import Path

from virtual_embryo.runtime import single_thread_environment
single_thread_environment()
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from .evaluate import type_mass
from .predict import predict
from .real_t1 import checksum, write_json
from .stage2_v101 import reference
from .stage3_v087 import read, SEEDS
from .train import load_checkpoint


def run(root,output):
    if output.exists():
        raise FileExistsError(output)
    ledger=read(root/'model-audit.json')
    if ledger['status']!='formal-qualified':
        raise ValueError('All formal early checks are required')
    comparisons=[]
    for train in SEEDS:
        path=root/f'formal-{train}/growth/dynamics.pt'
        assert checksum(path)==ledger['formal'][str(train)]['arms']['growth']['checkpoint_sha256']
        m=load_checkpoint(path)
        source=reference(m.type_vocab,m.representation_id)
        n_types=len(m.type_vocab)
        counts=torch.bincount(source.cell_type,minlength=n_types)
        occupied=counts>0
        assert int(occupied.sum())==21
        for alpha in (1.,.75):
            for seed in (17,29,43):
                motion_seed=np.random.SeedSequence(seed).spawn(3)[0]
                inference=int(motion_seed.generate_state(1,dtype='uint64')[0])
                p=predict(m,source,[2],seed=inference,extrapolate_alpha=alpha)[2]
                ancestry=torch.bincount(source.cell_type,weights=p.weight,minlength=n_types)
                endpoint=type_mass(p)
                ess=float(p.diagnostics['ess'])
                assert torch.isfinite(ancestry).all() and torch.isfinite(endpoint).all()
                assert np.isclose(float(ancestry.sum()),1.) and np.isclose(float(endpoint.sum()),1.)
                table={name:dict(source_count=int(counts[k]),source_mass=float(counts[k])/len(source.z),
                                   source_weighted=float(ancestry[k]),endpoint_soft_weighted=float(endpoint[k]))
                       for k,name in enumerate(m.type_vocab)}
                checks=dict(ess=ess>=600,lower=float(endpoint[occupied].min())>=.001,
                            upper=float(endpoint[occupied].max())<=.4)
                comparison=dict(train=train,alpha=alpha,output_seed=seed,ESS=ess,checks=checks,
                                passed=all(checks.values()),source_types=table,
                                endpoint_min=float(endpoint[occupied].min()),endpoint_max=float(endpoint[occupied].max()),
                                ancestry_min=float(ancestry[occupied].min()),ancestry_max=float(ancestry[occupied].max()),
                                offending={name:r['endpoint_soft_weighted'] for name,r in table.items()
                                           if r['source_count'] and not .001<=r['endpoint_soft_weighted']<=.4})
                comparisons.append(comparison)
    write_json(output,dict(passed=all(r['passed'] for r in comparisons),
               type_definition='weight @ endpoint.type_probs; gates on the 21 types present at E9.5; also report mass by measured source label',
               reference_cells=len(source.z),rows=comparisons,minimum_ess=min(r['ESS'] for r in comparisons),
               min_endpoint_mass=min(r['endpoint_min'] for r in comparisons),max_endpoint_mass=max(r['endpoint_max'] for r in comparisons)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        run(a.run,a.output)
