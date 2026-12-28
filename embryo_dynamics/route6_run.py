"""Run the registered development stop or complete six-branch early qualification."""
from .route6_protocol import (ARMS, CODE, COS3A, GAMMAS, ROOT, SEEDS, STAGE0, STAGES, SW3A, TYPES,
                              choose, isolate, read, register, registration, save, sha, verify)

if __name__ == '__main__':
    isolate()

from dataclasses import asdict, replace
import shutil
import time

import numpy as np
import torch

from .diagnostics_early import centroid_displacements
from .evaluate import weighted_moments
from .route6_expression import ExpressionSplit, array_sha
from .route6_model import Calibration, CalibratedBranch, corrected, prior_prediction, statistics
from .stage1 import early_splits
from .stage3 import LatentGate
from .train import FitConfig, load_checkpoint


def training_rows(stages):
    archive = ROOT/'train-rows.npz'
    fields = {}
    for n,s in zip(STAGES,stages):
        r = np.flatnonzero(s.split=='train')
        fields.update({n+'_rows':r,n+'_barcodes':s.barcodes[r],n+'_types':s.types[r]})
    if not archive.exists():
        np.savez_compressed(archive,**fields)
    with np.load(archive,allow_pickle=False) as saved:
        for k,v in fields.items():
            np.testing.assert_array_equal(v,saved[k])
    return sha(archive)


def fit_all(seeds,stages,p,gamma):
    train_hash = training_rows(stages)
    choice = read(CODE/'runs/astra-stage3-01/3B-choice.json')
    locks = {}
    for seed in seeds:
        for arm in ARMS:
            key = f'{seed}-{arm}'
            source = p['priors'][key]
            path = CODE/source['path']
            verify(path,source['sha256'])
            folder = ROOT/'models'/key
            folder.mkdir(parents=True)
            cp = folder/'prior.pt'
            shutil.copyfile(path,cp)
            verify(cp,source['sha256'])
            model = load_checkpoint(cp)
            expected = FitConfig(**dict(choice['locked_config'],seed=seed))
            # The dev training file predates the locked source-label inference override.
            if (replace(model.config,source_type_first_day=True)!=expected
                    or (seed!=17 and not model.config.source_type_first_day)
                    or (model.growth is not None)!=(arm=='growth') or model.config.freeze_dissipative_factor):
                raise ValueError('Wrong historical 3B branch or configuration')
            x,y = [s.snapshot(s.split=='train',model.type_vocab) for s in stages]
            base = prior_prediction(model,x,17)
            vocab = np.asarray(model.type_vocab)
            stats = statistics(base.z.numpy(),vocab[x.cell_type.numpy()],y.z.numpy(),vocab[y.cell_type.numpy()])
            nondeg = stats['r0_norm']>1e-4 or stats['sum_w']>0 or abs(stats['alpha']-1)>1e-4
            save(folder/'fit.json',dict(stats=stats,train_rows_sha256=train_hash,prior=source,
                 seed=seed,arm=arm,source_type_first_day=True,training_config=asdict(model.config),
                 training_prior_z_sha256=array_sha(base.z.numpy()),nondegenerate=nondeg))
            locks[key] = dict(prior=sha(cp),fit=sha(folder/'fit.json'))
            print('Fit',key,'norm(r0)',stats['r0_norm'],'sum(w)',stats['sum_w'],'alpha',stats['alpha'],flush=True)
    split = 'validation' if seeds==(17,) else 'stage0'
    lock = ROOT/f'{split}-lock.json'
    save(lock,dict(registration=sha(ROOT/'registration.json'),train_rows=train_hash,models=locks,
                   gammas=list(GAMMAS) if gamma is None else [gamma],
                   selection_sha256=None if gamma is None else sha(ROOT/'gamma-lock.json')))
    return lock


def load_branch(key,lock,gamma):
    if gamma not in lock['gammas']:
        raise ValueError('Gamma is not in this lock')
    folder = ROOT/'models'/key
    for name,file in [('prior','prior.pt'),('fit','fit.json')]:
        verify(folder/file,lock['models'][key][name])
    fit = read(folder/'fit.json')
    verify(ROOT/'train-rows.npz',fit['train_rows_sha256'])
    return CalibratedBranch(load_checkpoint(folder/'prior.pt'),Calibration.from_stats(fit['stats']),gamma)


def latent(gate,pred,arm,formal):
    geometry = centroid_displacements(gate.x,gate.y,pred)
    cos = {k:v['cosine'] for k,v in geometry['by_source_label'].items()}
    m = dict(sw=gate.sw(pred.z,pred.weight),copy_sw=gate.copy_sw,
             variance_ratio=float(weighted_moments(pred)[1].trace())/gate.var,cosines=cos,ess=pred.diagnostics['ess'])
    if formal:
        ref = gate.measure(pred)
        if any(m[k]!=ref[k] for k in m):
            raise ValueError('Metrics differ from stage3')
    worst = min(cos,key=cos.get)
    c = cos[worst]
    return dict(**m,worst_type=worst,min_cosine=c,centroids=geometry,
                checks=dict(variance=.85<=m['variance_ratio']<=1.15,sw=m['sw']<m['copy_sw'],
                            classes=sorted(cos)==sorted(TYPES),worst_cosine=c>=.50),
                diagnostic_3A=dict(blood=cos.get('Blood'),blood_ge_080=cos.get('Blood',-1)>=.8,
                        delta_sw=m['sw']-SW3A[arm],sw_at_most_reference=m['sw']<=SW3A[arm],
                        delta_min_cosine=c-COS3A[arm],min_cosine_at_least_reference=c>=COS3A[arm]))


def archive_prediction(folder,pred,base):
    z = pred.z.numpy()
    dz = z-base.z.numpy()
    np.savez_compressed(folder/'particles.npz',z=z,weight=pred.weight.numpy(),type_probs=pred.type_probs.numpy(),
                        delta_z=dz)
    return dict(z_sha256=array_sha(z),weights_sha256=array_sha(pred.weight.numpy()),
                delta_rms=float(np.mean(dz**2)**.5),max_abs_delta=float(abs(dz).max()),
                changed_rows=int(np.any(dz!=0,axis=1).sum()))


def evaluate(stages,p,lock_path):
    lock = read(lock_path)
    verify(ROOT/'registration.json',lock['registration'])
    formal = lock['selection_sha256'] is not None
    if formal:
        verify(ROOT/'gamma-lock.json',lock['selection_sha256'])
    split = 'stage0' if formal else 'validation'
    folder = ROOT/split
    folder.mkdir()
    rows = [np.flatnonzero(s.split!='train' if formal else s.split=='validation') for s in stages]
    for n,s,r in zip(STAGES,stages,rows):
        if formal:
            np.testing.assert_array_equal(r,np.load(STAGE0/f'{n}_holdout_rows.npy',allow_pickle=False))
        np.savez_compressed(folder/f'{n}-rows.npz',rows=r,barcodes=s.barcodes[r],types=s.types[r],
                            z=s.z[r],split=s.split[r])
    vocab = tuple(sorted(set.union(*(set(s.types[s.split=='train']) for s in stages))))
    gate = LatentGate(tuple(s.snapshot(r,vocab) for s,r in zip(stages,rows)))
    results = {}
    with ExpressionSplit(split,stages,rows,p) as expression:
        for key in lock['models']:
            seed,arm = key.split('-')
            branch = load_branch(key,lock,lock['gammas'][0])
            fit = read(ROOT/'models'/key/'fit.json')
            base = prior_prediction(branch.prior,gate.x,17)
            null = corrected(base,gate.x,replace(branch.calibration,delta=np.zeros_like(branch.calibration.delta),
                             r0=np.zeros_like(branch.calibration.r0),alpha=1.),1.)
            for field in ('z','weight','type_probs'):
                if not torch.equal(getattr(null,field),getattr(base,field)):
                    raise ValueError('Null calibration changed forecast')
            baseline = folder/key/'prior'
            baseline.mkdir(parents=True)
            orig = dict(metrics=latent(gate,base,arm,formal),particles=archive_prediction(baseline,base,base),
                        expression=expression.measure(base,baseline,null=null))
            save(baseline/'metrics.json',orig)
            for gamma in lock['gammas']:
                # Use the same public prediction entry point as the coordinator.
                pred = replace(branch,gamma=gamma).forecast(gate.x,17)
                for field in ('weight','type_probs'):
                    if not torch.equal(getattr(pred,field),getattr(base,field)):
                        raise ValueError('Changed frozen branch output')
                dest = folder/key/f'gamma-{gamma:g}'
                dest.mkdir()
                coords = archive_prediction(dest,pred,base)
                m = latent(gate,pred,arm,formal)
                expr = expression.measure(pred,dest)
                if expr['ancestry_sha256']!=orig['expression']['ancestry_sha256']:
                    raise ValueError('Calibrated expression changed paired origins')
                b = orig['metrics']
                inc = dict(delta_sw=m['sw']-b['sw'],delta_min_cosine=m['min_cosine']-b['min_cosine'],
                           variance_convergence=abs(b['variance_ratio']-1)-abs(m['variance_ratio']-1),
                           delta_expression={k:v-orig['expression']['scores'][k] for k,v in expr['scores'].items()},
                           nondegenerate=fit['nondegenerate'],actual_change=coords['changed_rows']>0)
                data = dict(seed=int(seed),arm=arm,gamma=gamma,model_lock_sha256=sha(lock_path),
                            controls_sha256=sha(folder/'controls.json'),metrics=m,expression=expr,
                            particles=coords,increment=inc)
                save(dest/'metrics.json',data)
                results[(key,gamma)] = data
                print(split,key,'gamma',gamma,'SW',m['sw'],'variance',m['variance_ratio'],
                      'worst cosine',m['min_cosine'],'expression',expr['checks'],flush=True)
    return results


def complete(status,failed,gamma):
    files = sorted(p for p in ROOT.rglob('*') if p.is_file())
    save(ROOT/'decision.json',dict(status=status,failed=failed,gamma=gamma,formal_seeds=
         list(SEEDS) if gamma is not None else [],future_data_opened=[],elapsed_seconds=time.monotonic()-START,
         artifacts_sha256={str(p.relative_to(ROOT)):sha(p) for p in files}))
    print(status,failed,flush=True)


def run():
    register()
    p = registration()
    for n in STAGES:
        for path in (STAGE0/f'{n}_holdout_rows.npy',CODE/f'data/latents/{n}_latents.npz'):
            verify(path,p['inputs'][str(path.relative_to(CODE))])
    stages, records = early_splits(CODE/'data/latents',STAGE0)
    save(ROOT/'split.json',records)
    devlock = fit_all((17,),stages,p,None)
    dev = evaluate(stages,p,devlock)
    options = {g:{a:dev[(f'17-{a}',g)] for a in ARMS} for g in GAMMAS}
    gamma = choose(options)
    passed = {str(g):{a:dict(variance=v['metrics']['checks']['variance'],expression=v['expression']['checks'],
                              sw=v['metrics']['sw']) for a,v in pair.items()} for g,pair in options.items()}
    save(ROOT/'gamma-lock.json',dict(gamma=gamma,development=passed,
         mean_sw={str(g):sum(v['metrics']['sw'] for v in pair.values())/2 for g,pair in options.items()},
         fit_lock_sha256=sha(devlock),receipts={str(k):sha(ROOT/'validation'/k[0]/f'gamma-{k[1]:g}'/'metrics.json')
                                               for k in dev}))
    if gamma is None:
        complete('development_failed',['both_gamma_ineligible'],None)
        return
    lock_path = fit_all(SEEDS,stages,p,gamma)
    formal = evaluate(stages,p,lock_path)
    failed = []
    summary = {}
    for (key,_),v in formal.items():
        checks = {**v['metrics']['checks'],**v['expression']['checks'],
                  'nondegenerate':v['increment']['nondegenerate'],'actual_change':v['increment']['actual_change']}
        failed.extend(f'{key}.{k}' for k,b in checks.items() if not b)
        summary[key] = dict(checks=checks,diagnostic_3A=v['metrics']['diagnostic_3A'],increment=v['increment'])
    save(ROOT/'formal-results.json',summary)
    if not failed:
        save(ROOT/'handoff.json',dict(lock_sha256=sha(lock_path),gamma=gamma,seeds=list(SEEDS),branches=list(ARMS),
             loader='embryo_dynamics.route6_run.qualified_branch(train_seed, arm)',
             forecast='branch.forecast(source, inference_seed) returns Prediction.z in raw decoder coordinates and Prediction.weight in input row order',
             source='Use original formal E9.5 source rows and model vocabulary; Stage.snapshot(rows, branch.prior.type_vocab), time=1',
             streams='embryo_dynamics.stage5.streams({seed: output_seed, train_seed: train_seed}) returns inference_seed, rng_resample, rng_transfer; output_seed in (17,29,43)',
             expression='stage3 transfer_with_fixed_decoder(decoder, X_source, Z_source, pred.z.numpy(), pred.weight.numpy(), rng_resample, rng_transfer, renormalize_target_sum=10000.); full gene order, batch size 64, positive_mode=sample',
             decoder_id=p['decoder_id'],future_freeze_and_scoring='coordinator'))
    complete('early_failed' if failed else 'early_passed',failed,gamma)


def qualified_branch(train_seed,arm):
    if train_seed not in SEEDS or arm not in ARMS:
        raise ValueError('Unknown formal branch')
    # The inference process can coexist with independent changes to later scoring code.
    interface_path = ROOT/'interface-lock.json'
    if interface_path.exists():
        interface = read(interface_path)
        verify(ROOT/'decision.json', interface['decision_sha256'])
        verify(ROOT/'registration.json', interface['registration_sha256'])
        p = read(ROOT/'registration.json')
        verify(CODE/'embryo_dynamics/route6_run.py', interface['loader_sha256'])
        for relative in interface['registered_dependencies']:
            verify(CODE/relative, p['code'][relative])
    else:
        p = registration()
    decision = read(ROOT/'decision.json')
    if decision['status']!='early_passed':
        raise ValueError('No early-qualified family')
    path = ROOT/'stage0-lock.json'
    verify(path,decision['artifacts_sha256'][path.name])
    lock = read(path)
    verify(ROOT/'registration.json',lock['registration'])
    verify(ROOT/'gamma-lock.json',lock['selection_sha256'])
    branch = load_branch(f'{train_seed}-{arm}',lock,decision['gamma'])
    if branch.prior.representation_id != p['decoder_id']:
        raise ValueError('Wrong coordinate system')
    return branch


if __name__=='__main__':
    START = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run()
