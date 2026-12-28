"""Run the preregistered stage-2 screen and formal early gates. All input observations are early."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import json

from virtual_embryo.runtime import single_thread_environment
single_thread_environment()
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from virtual_embryo.calibration import fit_calibration, calibrate
from virtual_embryo.release import ASSETS, _manifest, _verify
from .contracts import Snapshot
from .early_expression_v101 import score_early
from .evaluate import type_mass, weighted_moments
from .predict import predict
from .real_t1 import CODE, write_json, checksum
from .stage3 import inputs, LatentGate
from .stage3_v087 import configuration, fit_pair, read, SEEDS, BRANCHES
from .train import load_checkpoint


def reference(vocab, model_id):
    path=ASSETS/'reference.npz'
    _verify(path,_manifest()['reference_npz_sha256'])
    with np.load(path) as a:
        assert len(a['z'])==1706 and a['model_id'].item()==model_id
        labels=torch.tensor([vocab.index(t) for t in a['coarse']])
        return Snapshot(torch.from_numpy(a['z']).double(),labels,1,model_id,vocab)


def diagnostics(model, gate, source):
    def describe(sample, prediction):
        summary={}
        for k in sample.cell_type.unique().tolist():
            mask=sample.cell_type==k
            z, w=prediction.z[mask], prediction.weight[mask]
            w=w/w.sum()
            center=w @ z
            # All observed starts have equal weights. Day one uses fixed source types.
            shift=center-sample.z[mask].mean(0)
            vel=model.motion.velocity[k]*model.latent_scale
            summary[sample.type_vocab[k]]=dict(count=int(mask.sum()),variance=float(w @ (z-center).square().sum(1)),
                    source_variance=float(sample.z[mask].var(0,unbiased=False).sum()),shift_norm=float(shift.norm()),
                    velocity_norm=float(vel.norm()))
        return summary
    held=predict(model,gate.x,[1],seed=17)[1]
    obs=torch.bincount(gate.y.cell_type,minlength=len(model.type_vocab)).to(held.z)/len(gate.y.z)
    result=dict(early_type_tv=float((type_mass(held)-obs).abs().sum()/2),early_by_type=describe(gate.x,held),
                extrapolation={})
    for k,label in enumerate(gate.y.type_vocab):
        target=gate.y.z[gate.y.cell_type==k]
        if len(target)>1 and label in result['early_by_type']:
            target_variance=float(target.var(0,unbiased=False).sum())
            row=result['early_by_type'][label]
            row['observed_target_variance']=target_variance
            row['within_type_variance_ratio']=row['variance']/target_variance if target_variance else None
    for alpha in (1.,.75):
        p=predict(model,source,[2],seed=17,extrapolate_alpha=alpha)[2]
        # With D=.005 the finite cohort has sampling noise. The paired D=0
        # trajectory isolates the deterministic centroid pullback.
        deterministic=replace(model,config=replace(model.config,diffusion=0.))
        no_noise=predict(deterministic,source,[2],seed=17,extrapolate_alpha=alpha)[2]
        detail=describe(source,p)
        errors=[]
        for k in source.cell_type.unique().tolist():
            label=model.type_vocab[k]
            mask=source.cell_type==k
            shift=(no_noise.z[mask]-source.z[mask]).mean(0)
            v=model.latent_scale*model.motion.velocity[k]
            error=float((shift-alpha*v).norm())
            detail[label]['centroid_pullback_no_noise_norm']=error
            errors.append(error)
            if model.motion.new_type[k]:
                detail[label]['progenitor']=model.type_vocab[int(model.motion.neighbor[k])]
        v=float(weighted_moments(p)[1].trace())
        audit=dict(total_variance=v,unweighted_variance=float(p.z.var(0,unbiased=False).sum()),
                   within_median=np.median([d['variance'] for d in detail.values()]),
                   mean_particle_displacement=float((p.z-source.z).norm(dim=1).mean()),
                   mean_centroid_displacement=float((p.weight @ p.z-source.z.mean(0)).norm()),
                   max_centroid_pullback_no_noise=max(errors), by_source_type=detail,ESS=p.diagnostics['ess'])
        assert all(np.isfinite(v) for k,v in audit.items() if k!='by_source_type')
        if model.config.dissipative_center_mode=='moving' and max(errors)>1.e-9:
            raise ValueError(f'Unexpected deterministic centroid bias {max(errors)}')
        result['extrapolation'][str(alpha)]=audit
    return result


def inspect_pair(config, train, gate, source, folder):
    audit=fit_pair(config,train,gate,folder)
    for branch in BRANCHES:
        model=load_checkpoint(folder/branch/'dynamics.pt')
        arm=audit['arms'][branch]
        arm.update(diagnostics(model,gate,source))
    write_json(folder/'model-audit.json',audit)
    return audit


def grid_summary(name, cfg, audit):
    records=audit['arms']
    m=[records[k]['latent'] for k in BRANCHES]
    checks=dict(variance=all(.87<=z['variance_ratio']<=1.15 for z in m),
                sw=all(z['sw']<z['copy_sw'] for z in m) and m[1]['sw']<=.35,
                cosine=all(len(z['cosines'])==11 and min(z['cosines'].values())>=.50 for z in m),
                optimization=records['zero']['median_shared_vel_rel_change']>=.05 and audit['objective_decreased'])
    return dict(name=name,config=asdict(cfg),checks=checks,eligible=all(checks.values()),
                worst_sw=max(z['sw'] for z in m),zero_sw=m[0]['sw'],growth_sw=m[1]['sw'],
                variance=[z['variance_ratio'] for z in m],blood=[z['cosines']['Blood'] for z in m],
                worst_cos=min(min(z['cosines'].values()) for z in m),
                delta_rel=records['zero']['median_shared_vel_rel_change'],objective=[audit['joint_first50'],audit['joint_last50']])


def screen(out):
    train,held,evidence=inputs(CODE/'data')
    source=reference(train[0].type_vocab,train[0].representation_id)
    gate=LatentGate(held)
    write_json(out/'early-inputs.json',evidence)
    base=replace(configuration(6.,3e-4),freeze_dissipative_factor=True)
    records,detail=[],{}
    for lr in (3.e-4,1.e-4):
        for kappa in (.02,.03,.05):
            pair=[]
            for mode in ('pooled','moving'):
                name=f'{mode}-k{kappa:g}-lr{lr:g}'
                cfg=replace(base,learning_rate=lr,dissipative_kappa=kappa,dissipative_center_mode=mode)
                audit=inspect_pair(cfg,train,gate,source,out/name)
                row=grid_summary(name,cfg,audit)
                detail[name]=audit
                records.append(row)
                pair.append(row)
                print(name,row['checks'],row['variance'],row['worst_sw'],flush=True)
                write_json(out/'model-audit.json',dict(screen=detail,formal={}))
                write_json(out/'screen.json',dict(grid=records,selected=None,status='screening'))
            pooled,moving=pair
            if (moving['worst_cos']<.5 or any(moving[k]-pooled[k]>.02 for k in ('zero_sw','growth_sw'))):
                write_json(out/'screen.json',dict(grid=records,selected=None,status='stop-moving',pair=[r['name'] for r in pair]))
                return
        pool=[r for r in records if r['eligible']]
        if pool:
            best=min(pool,key=lambda r:r['worst_sw'])
            moving=[r for r in pool if r['config']['dissipative_center_mode']=='moving']
            if moving:
                opt=min(moving,key=lambda r:r['worst_sw'])
                if opt['worst_sw']<=best['worst_sw']+.005:
                    best=opt
            write_json(out/'screen.json',dict(grid=records,selected=best,status='qualified'))
            return
    write_json(out/'screen.json',dict(grid=records,selected=None,status='stop-no-config'))


def formal(out):
    selected=read(out/'screen.json')['selected']
    if selected is None:
        raise ValueError('The screen must qualify a configuration first')
    base=configuration(6.,selected['config']['learning_rate'])
    base=replace(base,**selected['config'])
    train,held,_=inputs(CODE/'data')
    gate=LatentGate(held)
    source=reference(train[0].type_vocab,train[0].representation_id)
    ledger=read(out/'model-audit.json')
    caltests={}
    for seed in SEEDS:
        folder=out/f'formal-{seed}'
        audit=inspect_pair(replace(base,seed=seed),train,gate,source,folder)
        ledger['formal'][str(seed)]=audit
        models={}
        for branch in BRANCHES:
            arm=audit['arms'][branch]
            m=load_checkpoint(folder/branch/'dynamics.pt')
            models[branch]=(m,None,0.)
            arm['formal_latent_passed']=arm['latent']['passed'] and arm['median_shared_vel_rel_change']>=.05 and audit['objective_decreased']
        expr=score_early(models,[('transfer',True),('sampled',True)],folder/'early-expression.json')
        for branch in BRANCHES:
            audit['arms'][branch]['expression']=expr[branch]
        samples={s:{b:a['expression']['sampled-1'] for b,a in v['arms'].items()} for s,v in ledger['formal'].items()}
        write_json(out/'early-sampled-cp10k.json',samples)
        m=models['growth'][0]
        prior=predict(m,train[0],[1],seed=17)[1]
        cal=fit_calibration(train[0],prior,train[1])
        write_json(folder/'calibration.json',dict(labels=list(cal.labels),delta=cal.delta.tolist(),
                   r0=cal.r0.tolist(),alpha=float(cal.alpha),prediction_seed=17))
        early=predict(m,held[0],[1],seed=17)[1]
        caltests[str(seed)]={str(g):gate.measure(calibrate(held[0],early,cal,gamma=g)) for g in (0.,.5)}
        ledger['calibration']=caltests
        passed=all(v['formal_latent_passed'] and v['expression']['transfer-1']['passed'] for v in audit['arms'].values())
        ledger['status']='formal-running' if passed else 'stop-formal'
        write_json(out/'model-audit.json',ledger)
        if not passed:
            return
    use_half=all(v['0.5']['sw']<v['0.0']['sw'] and .85<=v['0.5']['variance_ratio']<=1.15 for v in caltests.values())
    ledger.update(status='formal-qualified',gamma=.5 if use_half else 0.)
    write_json(out/'model-audit.json',ledger)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['screen','formal'])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        (screen if a.action=='screen' else formal)(a.output)
