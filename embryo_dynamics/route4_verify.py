"""Audit the saved early weights and reproduce their metrics independently of LatentGate."""
import csv
import json
from .route4_protocol import ARMS, CODE, ROOT, SHA, STAGES, STAGE0, digest, isolate, read, registration, save

if __name__ == '__main__':
    isolate()

import numpy as np
import torch
from .route4_score import decision


def held(name):
    with np.load(CODE/f'data/latents/{name}_latents.npz',allow_pickle=False) as data:
        rows = np.load(STAGE0/f'{name}_holdout_rows.npy',allow_pickle=False)
        np.testing.assert_array_equal(np.flatnonzero(data['split'] != 'train'),rows)
        return data['Z'][rows],data['celltype_coarse'][rows]


def forward_numpy(state, x, growth):
    a = {k:v.numpy() for k,v in state.items()}
    z = (x-a['center'])/a['scale']
    logmass = np.zeros(len(x),dtype=np.float32)
    def linear(arg,key):
        h = arg @ a[key+'.weight'].T
        if key+'.bias' in a:
            h += a[key+'.bias']
        return h
    for step in range(4):
        t = np.full((len(z),1),step/2-1,dtype=z.dtype)
        arg = np.concatenate((z,t),axis=1)
        if growth:
            g = linear(np.tanh(linear(arg,'rate.net.0')),'rate.net.2')
            logmass += .125*np.tanh(g[:,0])
        v = linear(arg,'forward_field.skip') + linear(
            np.tanh(linear(arg,'forward_field.hidden')),'forward_field.out')
        z = z + .25*v
    weights = np.exp(logmass.astype('f8'))
    return (z*a['scale']+a['center']).astype('f8'), weights/weights.sum()


def independent_sw(projected_z, w, target_quantiles):
    distances = []
    for z, (y, cy) in zip(projected_z,target_quantiles):
        # Integrate squared quantile difference over the union of empirical mass boundaries.
        order = np.argsort(z)
        z, cz = z[order], np.minimum(1.,np.cumsum(w[order]))
        cz[-1] = 1.
        levels = np.unique(np.r_[0.,cz,cy])
        mids = .5*(levels[1:]+levels[:-1])
        diff = z[np.searchsorted(cz,mids)] - y[np.searchsorted(cy,mids)]
        distances.append(np.diff(levels) @ (diff**2))
    return float(np.sqrt(np.mean(distances)))


def audit():
    p = registration()
    locked = read(ROOT/'before-scoring.json')
    for s, fingerprint in locked['source_sha256'].items():
        if digest(CODE/s) != fingerprint:
            raise ValueError(f'Implementation changed after model lock: {s}')
    choice = read(ROOT/'decision.json')
    if json.loads(json.dumps(decision(p))) != choice:
        raise ValueError('Different family decision')
    (x, tx),(y,ty) = map(held,STAGES)
    x64, y64 = x.astype('f8'), y.astype('f8')
    directions = torch.randn(128, x.shape[1],dtype=torch.float64,generator=torch.Generator().manual_seed(0)).numpy()
    directions /= np.linalg.norm(directions,axis=1,keepdims=True)
    cy = np.arange(1,len(y)+1,dtype='f8')/len(y)
    target_quantiles = [(np.sort(projection),cy) for projection in directions @ y64.T]
    var_y = y64.var(axis=0).sum()
    shared = [k for k in np.unique(tx) if min(np.sum(tx==k),np.sum(ty==k)) >= 20]
    assert len(shared)==11
    table, checks = [], []
    for seed in [17]+choice['auxiliary_seeds_run']:
        for point in p['grid']:
            if seed!=17 and point['id'] not in choice['auxiliary_candidates']:
                continue
            folder = ROOT/f'seed-{seed}'/point['id']
            result = read(folder/'scores.json')
            zero_state = None
            for arm in ARMS:
                path = folder/f'{arm}.pt'
                saved = result['latent'][arm]
                if digest(path) != saved['checkpoint_sha256']:
                    raise ValueError(f'Weight mismatch: {path}')
                if seed==17 and digest(path) != locked['checkpoints'][point['id']][arm]:
                    raise ValueError('Changed primary weights')
                state = torch.load(path,weights_only=True,map_location='cpu')['state']
                if arm=='zero':
                    zero_state=state
                else:
                    for k,v in zero_state.items():
                        torch.testing.assert_close(v,state[k],rtol=0,atol=0)
                spectrum={}
                for direction in ('forward_field','reverse_field'):
                    spectrum[direction]={}
                    for layer,cap in (('skip',1.),('hidden',1.5),('out',1.5)):
                        norm=np.linalg.svd(state[f'{direction}.{layer}.weight'].numpy().astype('f8'),
                                           compute_uv=False)[0]
                        assert norm<=cap+2e-6
                        spectrum[direction][layer]=float(norm)
                z,w=forward_numpy(state,x,arm=='growth')
                ratio=float((w @ np.square(z-w@z).sum(axis=1))/var_y)
                sw=independent_sw(directions@z.T,w,target_quantiles)
                cos={}
                for k in shared:
                    mask=tx==k
                    origin=x64[mask].mean(axis=0)
                    d_ref=y64[ty==k].mean(axis=0)-origin
                    d_pred=(w[mask]/w[mask].sum())@z[mask]-origin
                    cos[k]=float((d_ref@d_pred)/(np.linalg.norm(d_ref)*np.linalg.norm(d_pred)))
                m=saved['metrics']
                err=dict(variance_ratio=abs(ratio-m['variance_ratio']),sw=abs(sw-m['sw']),
                         worst_absolute_cosine=max(abs(v-m['cosines'][k]) for k,v in cos.items()))
                if max(err.values())>1e-5:
                    raise ValueError(f'Numerical replay disagrees with Stage3: {err}')
                checks.append(dict(seed=seed,id=point['id'],arm=arm,errors=err,spectral_norms=spectrum))
                table.append(dict(seed=seed,**point,arm=arm,legacy=m['passed'],variance_ratio=m['variance_ratio'],
                                  sw=m['sw'],copy_sw=m['copy_sw'],min_cosine=saved['min_cosine'],
                                  worst_type=saved['worst_type'],blood=saved['blood'],ess=m['ess'],
                                  **{f'cos_{k}':v for k,v in m['cosines'].items()},
                                  expression=result['expression_status'],failed='|'.join(saved['failed']),
                                  paired_pass=result['passed'],checkpoint_sha256=saved['checkpoint_sha256']))
    with (ROOT/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    save(ROOT/'independent-replay.json',dict(protocol_sha256=SHA,method='NumPy forward Euler from raw '
         'checkpoint tensors; raw held counts, weighted moments, class centroid displacements and '
         'exact empirical quantile SW on the same 128 seed-0 directions; exact shared motion state '
         'and double-precision SVD bounds for both direction fields.',
         records=checks,max_errors={k:max(r['errors'][k] for r in checks) for k in checks[0]['errors']}))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    audit()
