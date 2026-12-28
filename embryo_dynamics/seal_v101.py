"""Freeze a qualified early candidate, generate all paired forecasts, then seal their hashes."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from virtual_embryo.runtime import single_thread_environment
single_thread_environment()
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from virtual_embryo.calibration import Calibration, calibrate
from virtual_embryo.expression import recover_expression
from virtual_embryo.release import ASSETS, _manifest, load_model, load_reference
from .expression_transport import write_transfer_h5ad
from .predict import predict
from .real_t1 import CODE, checksum, write_json
from .stage3_v087 import SEEDS as TRAINS, read
from .t1_baselines import _new_run
from .train import load_checkpoint

EARLY=CODE/'runs/v1.0.1-stage2-sde-01'
PREFLIGHT=CODE/'runs/v1.0.1-precheck-01'
OUTPUT=CODE/'runs/v1.0.1-output-ablation-01'
OUTPUT_SEEDS=(17,29,43)


def require(condition,message):
    if not condition:
        raise ValueError(message)


def verify(path,expected):
    require(checksum(path)==expected,f'Fingerprint mismatch: {path}')


def verify_files(root,files):
    for name,value in files.items():
        verify(root/name,value)


def registered_protocol():
    stage=read(EARLY/'model-audit.json')
    screen=read(EARLY/'screen.json')
    require(stage.get('status')=='formal-qualified' and screen['selected'], 'Missing early SDE qualification')
    require(set(stage['formal'])==set(map(str,TRAINS)), 'All three seeds must qualify')
    require(all(a['formal_latent_passed'] and a['expression']['transfer-1']['passed']
                for s in stage['formal'].values() for a in s['arms'].values()),'Missing joint early checks')
    qa=read(EARLY/'compatibility.json')
    require(qa['tests']['legacy']['success'] and qa['tests']['v1']['success'],'Unit tests must pass')
    boundary=read(PREFLIGHT/'boundary-01/metrics.json')
    health=read(EARLY/'e95-health.json')
    require(not boundary['passed'] and not all(boundary['gates'].values()),'Missing exclusion of branch b')
    require(health['passed'] and len(health['rows'])==18, 'The preregistered health gates must pass for all jobs')
    scope=dict(allow_a=True,allow_b=False,excluded_b='One-time B15 precheck failed',G2=False,
               amendment=str((EARLY/'a-only-amendment.md').relative_to(CODE)))
    ablation=read(OUTPUT/'scores.json')
    require(ablation['strongest']=='sampled-1' and ablation['sampled_cp10k'] and not ablation['dual'],
            'The registered output configuration differs from the completed ablation')
    files=[EARLY/'a-only-amendment.md',EARLY/'e95-health.json',EARLY/'screen-opens.json',EARLY/'formal-opens.json',
           PREFLIGHT/'proliferation.json',PREFLIGHT/'uot_flow.json',PREFLIGHT/'within_type.json',PREFLIGHT/'neon-decision.json',
           PREFLIGHT/'boundary-01/protocol.md',PREFLIGHT/'boundary-01/metrics.json',CODE/'embryo_dynamics/boundary_v101.py',
           CODE/'embryo_dynamics/health_v101.py',OUTPUT/'scores.json',EARLY/'protocol.json',EARLY/'screen.json',EARLY/'model-audit.json',
           EARLY/'compatibility.json',EARLY/'legacy-tests.log',EARLY/'v1-tests.log',
           CODE/'virtual_embryo/assets/reference.npz',ASSETS/'manifest.json',CODE/'encoder_decoder_v1/model/model.npz']
    files+=list(map(lambda n:CODE/n,read(EARLY/'protocol.json')['source_sha256']))
    files+=[Path(__file__),CODE/'embryo_dynamics/evaluation_v101.py',CODE/'embryo_dynamics/metrics/t1.py',
            CODE/'virtual_embryo/expression.py',CODE/'virtual_embryo/calibration.py',CODE/'virtual_embryo/representation.py']
    files+=[ASSETS/'validation'/n for n in _manifest()['validation']['files']]
    verify_files(CODE,read(EARLY/'protocol.json')['source_sha256'])
    for s in TRAINS:
        folder=EARLY/f'formal-{s}'
        path=folder/'growth/dynamics.pt'
        verify(path,stage['formal'][str(s)]['arms']['growth']['checkpoint_sha256'])
        files.extend([path,folder/'calibration.json'])
    jobs=[dict(id=f'a{tag}-t{train}-s{seed}',arm=f'a{tag}',alpha=alpha,train=train,seed=seed,
               gamma=stage['gamma'],checkpoint=str((EARLY/f'formal-{train}'/'growth/dynamics.pt').relative_to(CODE)),
               calibration=str((EARLY/f'formal-{train}/calibration.json').relative_to(CODE)))
          for tag,alpha in [('100',1.),('075',.75)] for train in TRAINS for seed in OUTPUT_SEEDS]
    protocol=dict(scope=scope,version='1.0.1 candidate',released_version='1.0.0',jobs=jobs,decoder='sampled',cp10k=True,
                  scorer_seed=0,source_sha256=_manifest()['reference_h5ad_sha256'],
                  validation=_manifest()['validation'],sources={str(p.relative_to(CODE)):checksum(p) for p in files},
                  pairing='eval1 / mean(eval2,eval3) / mean(all), 3 x 3 matched seeds',early_config=screen['selected']['config'],
                  calibration_gamma=stage['gamma'],benchmark=ablation['strongest'],
                  commands=['python -B -m embryo_dynamics.seal_v101 prepare --proposal NEW_PROPOSAL.json',
                            'python -B -m embryo_dynamics.seal_v101 freeze --proposal SIGNED_PROPOSAL.json --approved-sha APPROVED_SHA --run NEW_RUN',
                            'python -B -m embryo_dynamics.seal_v101 generate --run NEW_RUN',
                            'python -B -m embryo_dynamics.evaluation_v101 --run NEW_RUN'])
    return protocol


def prepare(proposal):
    protocol = registered_protocol()
    require(not proposal.exists(),'A proposal already exists')
    write_json(proposal,protocol)


def freeze(out,proposal,approved_sha):
    require(approved_sha and len(approved_sha)==64,'A signed proposal fingerprint is required')
    verify(proposal,approved_sha)
    f=read(proposal)
    require(f == registered_protocol(), 'Proposal differs from the qualified evidence')
    verify_files(CODE,f['sources'])
    with _new_run(out) as staged:
        (staged/'freeze.json').write_bytes(proposal.read_bytes())
        write_json(staged/'approval.json',dict(approved_manifest_sha256=approved_sha,scope=f['scope']))


def generate(out):
    require(not (out/'seal.json').exists(),'Predictions are already sealed')
    f=read(out/'freeze.json')
    require(f == registered_protocol(), 'Frozen protocol differs from the qualified evidence')
    verify_files(CODE,f['sources'])
    model=load_model()
    cohort=load_reference(model)
    directory=out/'predictions'
    directory.mkdir(exist_ok=True)
    records={}
    for job in f['jobs']:
        path=directory/job['id']
        if not path.exists():
            m=load_checkpoint(CODE/job['checkpoint'])
            raw=read(CODE/job['calibration'])
            calibration=Calibration(tuple(raw['labels']),np.array(raw['delta']),np.array(raw['r0']),raw['alpha'])
            motion_seed,rr,_=np.random.SeedSequence(job['seed']).spawn(3)
            inference=int(motion_seed.generate_state(1,dtype='uint64')[0])
            p=predict(m,cohort.snapshot,[2],seed=inference,extrapolate_alpha=job['alpha'])[2]
            end=calibrate(cohort.snapshot,p,calibration,gamma=job['gamma'])
            result=recover_expression(model.encoder,cohort,end,np.random.default_rng(rr),np.random.default_rng(job['seed']),
                                      decoder=f['decoder'],cp10k=f['cp10k'])
            x=result.expression
            sums=np.asarray(x.astype('f8').expm1().sum(axis=1)).ravel()
            err=float(np.max(abs(sums[sums>0]-10000))/10000)
            require(err<1e-4 and result.pre_resample_ess>=600,'Prediction fails registered mass or CP10K checks')
            with _new_run(path) as tmp:
                write_transfer_h5ad(tmp/'prediction.h5ad',result,model.encoder.output_genes,cohort.barcodes,'E9.5')
                np.savez_compressed(tmp/'endpoints.npz',prior_z=p.z.numpy(),z=end.z.numpy(),weight=end.weight.numpy(),
                        type_probs=end.type_probs.numpy(),barcodes=cohort.barcodes,type_vocab=np.asarray(m.type_vocab),
                        ancestry=result.source_indices)
                record=dict(job=job,freeze_sha256=checksum(out/'freeze.json'),inference_seed=inference,
                            files={n:checksum(tmp/n) for n in ['prediction.h5ad','endpoints.npz']},
                            latent_variance=float(end.z.var(0,unbiased=False).sum()),
                            weighted_variance=float(end.weight @ (end.z-end.weight @ end.z).square().sum(1)),
                            ESS=result.pre_resample_ess,nonzero_fraction=x.nnz/np.prod(x.shape),
                            median_expm1_sum=float(np.median(sums)),max_relative_sum_error=err)
                write_json(tmp/'receipt.json',record)
        saved=read(path/'receipt.json')
        require(saved['job']==job and saved['freeze_sha256']==checksum(out/'freeze.json'),'Unregistered forecast')
        verify_files(path,saved['files'])
        records[job['id']]=checksum(path/'receipt.json')
        print('frozen prediction',job['id'],flush=True)
    require(len(records)==len(f['jobs'])==18,'Incomplete paired prediction set')
    write_json(out/'seal.json',dict(freeze_sha256=checksum(out/'freeze.json'),receipts=records))


def verify_seal(out):
    f,s=read(out/'freeze.json'),read(out/'seal.json')
    verify(out/'freeze.json',s['freeze_sha256'])
    require(f == registered_protocol(), 'Sealed protocol differs from the qualified evidence')
    verify_files(CODE,f['sources'])
    require(set(s['receipts'])=={j['id'] for j in f['jobs']},'Incomplete sealed pool')
    for j in f['jobs']:
        path=out/'predictions'/j['id']
        verify(path/'receipt.json',s['receipts'][j['id']])
        r=read(path/'receipt.json')
        require(r['job']==j and r['freeze_sha256']==s['freeze_sha256'],'Unregistered run')
        verify_files(path,r['files'])
    return f


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','freeze','generate','verify'])
    p.add_argument('--run',type=Path)
    p.add_argument('--proposal',type=Path)
    p.add_argument('--approved-sha')
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if a.action=='prepare':
            prepare(a.proposal.resolve())
        elif a.action=='freeze':
            freeze(a.run.resolve(),a.proposal.resolve(),a.approved_sha)
        elif a.action=='generate':
            generate(a.run.resolve())
        else:
            verify_seal(a.run.resolve())
