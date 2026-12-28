"""One prespecified source-side neighborhood prior, tested exclusively on the two early stages."""
import argparse
import json
from pathlib import Path

from virtual_embryo.runtime import single_thread_environment
single_thread_environment()
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from .drift.unbalanced_ot import prototypes, product_sinkhorn
from .precheck_v101 import corr, NAMES, SPLITS
from .real_t1 import CODE, checksum, write_json
from .stage1 import early_splits, STAGE0
from .train import _training_data

PRE=CODE/'runs/v1.0.1-precheck-01'


def correlations(x,y):
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:
        return {'spearman':0.,'pearson':0.}
    return {'spearman':corr(x,y),'pearson':corr(x,y,False)}


def fit(x,y):
    normal=StandardScaler().fit(x[:,None])
    model=Ridge(alpha=1.).fit(normal.transform(x[:,None]), y-y.mean())
    return float(normal.mean_[0]),float(normal.scale_[0]),float(model.intercept_),float(model.coef_[0])


def apply(params,x):
    mean,scale,intercept,coef=params
    return intercept+coef*(x-mean)/scale


def residual(x,control):
    return x-LinearRegression().fit(control[:,None],x).predict(control[:,None])


def fit_audit(x,y,depth,log_n):
    pred,actual,slopes=[],[],[]
    for i in range(len(x)):
        select=np.arange(len(x))!=i
        par=fit(x[select],y[select])
        pred.append(apply(par,x[i]))
        actual.append(y[i]-y[select].mean())
        slopes.append(par[-1])
    ry,rx=residual(y,log_n),residual(x,log_n)
    ranked_y,ranked_x=[residual(rankdata(v),rankdata(log_n)) for v in (y,x)]
    return dict(raw=correlations(x,y),parameters=fit(x,y),loo_pred=pred,loo_truth=actual,
                loo_rho=correlations(pred,actual)['spearman'],loo_r2=float(r2_score(actual,pred)),
                loo_depth=correlations(pred,depth),fold_slopes=slopes,
                partial_slope=float(np.dot(rx,ry)/np.dot(rx,rx)) if np.dot(rx,rx) else 0.,
                partial_spearman=correlations(ranked_x,ranked_y)['pearson'])


def nearest_prototype(u,labels,centers,types):
    idx=np.empty(len(u),dtype=int)
    for k in np.unique(labels):
        prototypes_of_type=np.flatnonzero(types==k)
        idx[labels==k]=prototypes_of_type[cdist(u[labels==k],centers[prototypes_of_type]).argmin(1)]
    return idx


def mass_rates(cost,a,b):
    active=a>0
    target=b>0
    cost=cost[np.ix_(active,target)]
    a,b=a[active],b[target]
    f,g,_,_,_=product_sinkhorn(cost,a,b,4.,2.)
    joint=a[:,None]*b*np.exp((f[:,None]+g-cost)/4.)
    result=np.zeros(len(active))
    result[active]=np.log(joint.sum(1)/a)
    return result


def within_audit(coords,labels,templates,values,shared,vocab,sign):
    c0,a,l0,i0=prototypes(*templates[0],512,17,return_assignment=True)
    c1,b,l1=prototypes(*templates[1],512,17)
    c0,c1,a,b,l0,l1=[v.numpy() for v in (c0,c1,a,b,l0,l1)]
    cost=cdist(c0,c1,'sqeuclidean')
    train_rate=mass_rates(cost,a,b)
    i0h=nearest_prototype(coords[0]['holdout'],labels[0]['holdout'],c0,l0)
    i1h=nearest_prototype(coords[1]['holdout'],labels[1]['holdout'],c1,l1)
    ah=np.bincount(i0h,minlength=len(a))/len(i0h)
    bh=np.bincount(i1h,minlength=len(b))/len(i1h)
    hold_rate=mass_rates(cost,ah,bh)
    result={}
    for title,idx,rate,split in [('train',i0,train_rate,'train'),('holdout',i0h,hold_rate,'holdout'),
                                  ('holdout_fixed_train_outcome',i0h,train_rate,'holdout')]:
        count=np.bincount(idx,minlength=len(a))
        totals=np.bincount(idx,weights=values[0][split],minlength=len(a))
        boundary=np.divide(totals,count,out=np.zeros_like(totals),where=count>0)
        by_type={}
        for name in shared:
            mask=(l0==vocab.index(name)) & (count>0)
            by_type[name]=dict(n=int(mask.sum()),rho=correlations(sign*boundary[mask],rate[mask])['spearman'])
        coeff=[v['rho'] for v in by_type.values()]
        result[title]=dict(classes=by_type,positive=int(sum(r>0 for r in coeff)),median=float(np.median(coeff)))
    return result


def run(output):
    if output.exists():
        raise FileExistsError(output)
    verify=json.loads((PRE/'proliferation.json').read_text())
    stages,inputs=early_splits(CODE/'data/latents',STAGE0)
    shared=verify['shared']
    vocab=tuple(sorted(set.union(*(set(s.types) for s in stages))))
    snapshots=[s.snapshot(s.split=='train',vocab) for s in stages]
    x,y,wx,wy,_,_,_,center,scale=_training_data(snapshots,'isotropic')
    coords,labels,values,means,depth_checks=[],[],[],{},{}
    for t,(name,s) in enumerate(zip(NAMES,stages)):
        mask=s.split=='train'
        u=(s.z.astype('f8')-center.numpy())/scale.numpy()
        kd=NearestNeighbors(n_neighbors=15).fit(u[mask])
        query={'train':kd.kneighbors(return_distance=False),'holdout':kd.kneighbors(u[~mask],return_distance=False)}
        coords.append(dict(train=u[mask],holdout=u[~mask]))
        labels.append({})
        values.append({})
        with np.load(PRE/'guarded-replay'/f'{name}-cell-scores.npz') as scores:
            depth=scores['depth']
        means[name],depth_checks[name]={},{}
        for split,rows in [('train',mask),('holdout',~mask)]:
            tags=s.types[rows]
            labels[t][split]=np.array([vocab.index(k) for k in tags])
            boundary=(s.types[mask][query[split]]!=tags[:,None]).mean(1)
            values[t][split]=boundary
            by_type={k:dict(n=int((tags==k).sum()),depth=float(depth[rows][tags==k].mean()),
                            boundary=float(boundary[tags==k].mean())) for k in np.unique(tags)}
            means[name][split]=by_type
            depth_checks[name][split]=dict(cells=correlations(boundary,depth[rows]),
                types=correlations([r['boundary'] for r in by_type.values()],[r['depth'] for r in by_type.values()]))
    logs=np.log([means[NAMES[0]]['train'][k]['n'] for k in shared])
    regressions={}
    vectors={}
    for split in SPLITS:
        a,b=[means[n][split] for n in NAMES]
        z=np.array([a[k]['boundary'] for k in shared])
        g=np.log([b[k]['n']/a[k]['n'] for k in shared])
        vectors[split]=z,g
        regressions[split]=fit_audit(z,g,np.array([a[k]['depth'] for k in shared]),logs)
    obs=vectors['holdout'][1]
    obs=obs-obs.mean()
    forecast=apply(regressions['train']['parameters'],vectors['holdout'][0])
    independent=dict(rho=correlations(forecast,obs)['spearman'],r2=float(r2_score(obs,forecast)),prediction=forecast.tolist())
    sign=int(np.sign(regressions['train']['parameters'][-1]))
    new=[k for k in means[NAMES[1]]['train'] if k not in shared]
    lo,hi=float(vectors['train'][0].min()),float(vectors['train'][0].max())
    coverage={k:bool(lo<=means[NAMES[1]]['train'][k]['boundary']<=hi) for k in new}
    templates=[(x,wx,snapshots[0].cell_type),(y,wy,snapshots[1].cell_type)]
    within=within_audit(coords,labels,templates,values,shared,vocab,sign)
    gates=dict(
        depth=all(abs(c)<=.5 for day in depth_checks.values() for fold in day.values() for level in fold.values() for c in level.values()),
        fold_prediction_depth=all(abs(c)<=.5 for reg in regressions.values() for c in reg['loo_depth'].values()),
        raw_rho=all(abs(reg['raw']['spearman'])>=.35 for reg in regressions.values()),
        loo=all(reg['loo_rho']>=.5 and reg['loo_r2']>0 for reg in regressions.values()),
        independent=independent['rho']>=.5 and independent['r2']>0,
        sign_consistent=all(sign*v>0 for v in regressions['train']['fold_slopes']) and sign*regressions['holdout']['parameters'][-1]>0,
        size_adjusted_sign=all(sign*reg[k]>0 for reg in regressions.values() for k in ('partial_slope','partial_spearman')),
        within_type=all(within[s]['positive']>=6 and within[s]['median']>=.15 for s in SPLITS),
        coverage=sum(coverage.values())>=6)
    write_json(output,dict(feature='B15',inputs=inputs,depth_source_sha={n:checksum(PRE/'guarded-replay'/f'{n}-cell-scores.npz') for n in NAMES},
            type_means=means,depth=depth_checks,regressions=regressions,shared=shared,sign=sign,
            independent=independent,train_support=[lo,hi],new_covered=coverage,within=within,
            gates=gates,passed=all(gates.values()),E10_observations=0))
    print(gates,'independent',independent['rho'],independent['r2'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        run(args.output)
