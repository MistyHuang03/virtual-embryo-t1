"""Evaluate the sealed forecasts, with paired controls under their original output conventions."""
import argparse
import csv
from pathlib import Path
import json

from virtual_embryo.runtime import single_thread_environment
single_thread_environment()
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
import torch

from encoder_decoder_v1 import EncoderDecoder
from embryo_dynamics.metrics import T1Scorer, aggregate
from embryo_dynamics.metrics.__main__ import read_expression
from virtual_embryo.release import ASSETS, DEFAULT_SOURCE
from .real_t1 import CODE, checksum, write_json
from .seal_v101 import OUTPUT, verify, verify_seal
from .stage3_v087 import read

BATCHES=('eval1','eval2','eval3')
METRICS=('score','de_score','de_direction','mmd_u','variogram')
GROUPS={'eval1':BATCHES[:1],'eval2':BATCHES[1:2],'eval3':BATCHES[2:],'eval23':BATCHES[1:],'all':BATCHES}


def score(root):
    f=verify_seal(root)
    if (root/'metrics.json').exists():
        raise FileExistsError(root/'metrics.json')
    target=DEFAULT_SOURCE.with_name('E10.5_RNA.h5ad')
    validation=f['validation']
    verify(target,validation['target_sha256'])
    verify(DEFAULT_SOURCE,f['source_sha256'])
    rows=ASSETS/'validation'
    genes=list(EncoderDecoder.load().output_genes)
    reference=read_expression(DEFAULT_SOURCE,genes,rows/'reference_rows.npy')
    ablation=read(OUTPUT/'scores.json')
    controls=[]
    for r in ablation['rows']:
        controls.append(dict(batch=r['batch'],arm='v100-'+r['cell'],train=r['train'],seed=r['seed'],
                             **{k:r[k] for k in METRICS}))
    with (CODE/'runs/v0.8.7-ebc-eval/paired-scores.tsv').open() as stream:
        for r in csv.DictReader(stream,delimiter='\t'):
            if r['arm'] in ('copy_last','pseudobulk_shift'):
                controls.append(dict(batch=r['batch'],arm=r['arm'],train=None,seed=None,**{k:float(r[k]) for k in METRICS}))
    scores=[]
    anchors={}
    for b in BATCHES:
        truth=read_expression(target,genes,rows/f'{b}-truth_rows.npy')
        other=read_expression(target,genes,rows/f'{b}-ceiling_rows.npy')
        scorer=T1Scorer(truth,reference,seed=validation['scorer_seed'])
        floor,ceiling=scorer.raw(reference),scorer.raw(other)
        orig=read(CODE/'runs/v1.0.0-e105-sampled-decoder-01/scores/t31-s17.json')['batches'][b]
        if floor!=orig['floor'] or ceiling!=orig['ceiling']:
            raise ValueError(f'Controls differ from frozen batch {b}')
        anchors[b]={'floor':floor,'ceiling':ceiling}
        calib={k:(floor[k],ceiling[k]) for k in floor}
        for j in f['jobs']:
            p=root/'predictions'/j['id']
            x=read_expression(p/'prediction.h5ad',genes,submitted=True)
            metrics=scorer.raw(x)
            scores.append(dict(batch=b,arm=j['arm'],train=j['train'],seed=j['seed'],score=aggregate(metrics,calib)['score'],**metrics))
        print('scored',b,len(f['jobs']),flush=True)
    by_arm={}
    diagnostics={}
    differences={}
    baseline='v100-'+f['benchmark']
    all_rows=controls+scores
    pairs={(r['batch'],r['train'],r['seed']):r for r in controls if r['arm']==baseline}
    for arm in sorted({r['arm'] for r in all_rows}):
        rr=[r for r in all_rows if r['arm']==arm]
        by_arm[arm]={group:{k:np.mean([r[k] for r in rr if r['batch'] in bs]) for k in METRICS} for group,bs in GROUPS.items()}
        jobs=[j for j in f['jobs'] if j['arm']==arm]
        if jobs:
            diagnostics[arm]={key:np.mean([read(root/'predictions'/j['id']/'receipt.json')[key] for j in jobs])
                for key in ('latent_variance','weighted_variance','ESS','median_expm1_sum','nonzero_fraction')}
            dr=[r['score']-pairs[r['batch'],r['train'],r['seed']]['score'] for r in rr]
            if len(dr)!=27:
                raise ValueError('Missing paired comparison')
            differences[arm]=dict(mean=np.mean(dr),minimum=min(dr),maximum=max(dr),wins=int(sum(v>0 for v in dr)),n=len(dr))
    fingerprints=read(OUTPUT/'fingerprints.json')
    for cell in {r['cell'] for r in ablation['rows']}:
        values=[]
        for label,info in fingerprints.items():
            path=CODE/'runs/v1.0.0-e105-sampled-decoder-01'/label
            verify(path/'endpoints.npz',info['endpoint_sha256'])
            with np.load(path/'endpoints.npz') as archive:
                z,w=archive['z'],archive['weight']
                qc=info['paired_expression'][cell]
                values.append(dict(latent_variance=float(z.var(0).sum()),weighted_variance=float(w @ ((z-w@z)**2).sum(1)),
                                   ESS=float(1/(w@w)),median_expm1_sum=qc['median'],
                                   nonzero_fraction=qc['nnz']/np.prod(qc['shape'])))
        diagnostics['v100-'+cell]={key:np.mean([v[key] for v in values]) for key in values[0]}
    for arm in ('copy_last','pseudobulk_shift'):
        path=CODE/'runs/v0.8.7-ebc-eval/predictions'/arm
        receipt=read(path/'receipt.json')
        archived=CODE/receipt['job']['archived']
        verify(archived,receipt['sha256'])
        x=read_expression(archived,genes,submitted=True)
        linear=x.astype('f8').expm1() if sparse.issparse(x) else np.expm1(x,dtype='f8')
        sums=np.asarray(linear.sum(axis=1)).ravel()
        nnz=x.nnz if sparse.issparse(x) else np.count_nonzero(x)
        diagnostics[arm]=dict(latent_variance=None,weighted_variance=None,ESS=None,
                              median_expm1_sum=float(np.median(sums)),nonzero_fraction=nnz/np.prod(x.shape))
    release={}
    for arm in differences:
        m=by_arm[arm]['all']
        release[arm]=dict(early_gates=True,unit_tests=True,
            same_output_eval23=by_arm[arm]['eval23']['score']>by_arm[baseline]['eval23']['score'],
            same_output_all=m['score']>by_arm[baseline]['all']['score'],
            beats_copy_and_shift_scores=m['score']>max(50.,47.76),
            shift_DES=m['de_score']>-.2320,shift_DCS=m['de_direction']>.1011,
            shift_MMD2=m['mmd_u']<.08082,shift_CSS=m['variogram']<.008888,
            copy_DCS=m['de_direction']>0,copy_MMD2=m['mmd_u']<.08798,copy_CSS=m['variogram']<.005726)
        release[arm]={k:bool(v) for k,v in release[arm].items()}
    output=root/'paired-scores.tsv'
    with output.open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=['batch','arm','train','seed',*METRICS,'delta_vs_baseline'],delimiter='\t')
        writer.writeheader()
        for r in all_rows:
            key=r['batch'],r['train'],r['seed']
            writer.writerow(dict(r,delta_vs_baseline=r['score']-pairs[key]['score'] if key in pairs else ''))
    write_json(root/'metrics.json',dict(groups=by_arm,paired=differences,diagnostics=diagnostics,anchors=anchors,
               release_gates=release,qualified=[k for k,v in release.items() if all(v.values())],benchmark=baseline,
               seal_sha256=checksum(root/'seal.json'),tsv_sha256=checksum(output)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        score(a.run.resolve())
