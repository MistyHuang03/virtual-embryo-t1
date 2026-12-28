"""Recompute the sealed two-level Route 4 early screen from standalone checkpoints."""
import argparse
from .route4_protocol import ARMS, CODE, ROOT, SHA, STAGE0, STAGES, digest, isolate, read, registration, save

if __name__ == '__main__':
    isolate()

import numpy as np
import torch
from torch.nn.functional import one_hot
from .contracts import Prediction
from .diagnostics_early import centroid_displacements
from .expression_transport import systematic_resample_indices
from .route4_expression import score_pair
from .route4_fit import allowed_points, array_sha, restore
from .stage2 import _streams
from .stage3 import LatentGate, inputs


def early_gate(p):
    _, held, split = inputs(CODE/'data')
    for i, name in enumerate(STAGES):
        rec = split[name]
        if (rec['n_train'],rec['n_holdout']) != (p['split']['train_rows'][i],p['split']['holdout_rows'][i]):
            raise ValueError('Changed early split')
    gate = LatentGate(held)
    observed = {}
    for name, stage in zip(STAGES, held):
        observed[name] = {label: dict(count=int((stage.cell_type==j).sum()),
                                      fraction=float((stage.cell_type==j).double().mean()))
                          for j,label in enumerate(stage.type_vocab)}
    return gate, dict(split=split, observed_type_distribution=observed, model_id=held[0].representation_id,
                      membership='Source annotation for prediction paths. Both observed snapshots supply their own labels.')


def latent_checks(m, arm, gates):
    cos = m['cosines']
    return dict(legacy_stage3=m['passed'], variance=.85 <= m['variance_ratio'] <= 1.15,
                sw_below_copy=m['sw'] < m['copy_sw'], positive_shared=len(cos)==11 and min(cos.values())>0,
                min_cosine=min(cos.values()) >= gates['min_cosine'][arm],
                blood=cos['Blood'] >= gates['blood_cosine_min'], sw=m['sw'] <= gates['sw_max'][arm])


def latent_arm(gate, arm, folder, seed, point, receipt, p):
    checkpoint = folder/f'{arm}.pt'
    sha = digest(checkpoint)
    if sha != receipt['weights'][arm]['sha256']:
        raise ValueError('Checkpoint differs from training receipt')
    model, item = restore(checkpoint)
    if (item['seed'], item['point'], item['arm']) != (seed, point, arm):
        raise ValueError('Wrong registered model')
    x = gate.x
    z, w, logmass = model.forecast(x.z)
    q = one_hot(x.cell_type,len(x.type_vocab)).to(x.z)
    pred = Prediction(z,w,q,1.,x.representation_id,x.type_vocab)
    m = gate.measure(pred)
    checks = latent_checks(m,arm,p['gates'])
    details = centroid_displacements(gate.x,gate.y,pred)
    idx = systematic_resample_indices(w.numpy(),len(w),_streams(17)[0])
    rows = np.load(STAGE0/'E8.5_holdout_rows.npy',allow_pickle=False)[idx]
    return pred, dict(checkpoint_sha256=sha, metrics=m, checks=checks, passed=all(checks.values()),
              failed=[k for k,v in checks.items() if not v], min_cosine=min(m['cosines'].values()),
              worst_type=min(m['cosines'],key=m['cosines'].get), blood=m['cosines']['Blood'],
              type_detail=details, source_type_mass={k:float(w[x.cell_type==j].sum()) for j,k in enumerate(x.type_vocab)},
              logmass_range=[float(logmass.min()),float(logmass.max())],
              prediction_sha256={'z':array_sha(z.numpy()),'weight':array_sha(w.numpy()),
                        'source_type_probs':array_sha(q.numpy())},
              resample_indices_sha256=array_sha(idx), resampled_original_rows_sha256=array_sha(rows))


def screen_seed(p, seed, replay=False):
    points = allowed_points(p, seed)
    if not points:
        raise ValueError('No eligible configurations for this seed')
    root = ROOT/f'seed-{seed}'
    gate, data = early_gate(p)
    def publish(path, value):
        if replay:
            if read(path) != value:
                raise ValueError(f'Exact replay mismatch: {path}')
        else:
            save(path,value)
    publish(root/'held-inputs.json',data)
    for point in points:
        folder = root/point['id']
        receipt = read(folder/'training.json')
        if (receipt['point'],receipt['seed'],receipt['protocol']) != (point,seed,SHA):
            raise ValueError('Unexpected training receipt')
        forecasts, latent = {}, {}
        for arm in ARMS:
            forecasts[arm], latent[arm] = latent_arm(gate,arm,folder,seed,point,receipt,p)
        # Both branches must use precisely the same frozen flow.
        torch.testing.assert_close(forecasts['zero'].z, forecasts['growth'].z, rtol=0, atol=0)
        if not torch.all(forecasts['zero'].weight == forecasts['zero'].weight[0]):
            raise ValueError('Zero must conserve each source particle mass')
        paired = all(latent[a]['passed'] for a in ARMS)
        expr = score_pair(gate,forecasts,latent) if paired else None
        reasons = [f'{arm}.latent.{k}' for arm in ARMS for k in latent[arm]['failed']]
        if expr:
            reasons.extend(f'{arm}.expression.{k}' for arm in ARMS for k in expr[arm]['failed'])
        row = dict(seed=seed,point=point,protocol=SHA,latent=latent,expression=expr,
                   expression_status='measured' if paired else 'skipped_pair_latent_gate',
                   failed=reasons,passed=not reasons)
        publish(folder/'scores.json',row)
        print('replay' if replay else 'screen',seed,point['id'],row['passed'],flush=True)


def ranking(rows):
    if not rows or not all(r['passed'] and r['expression'] for r in rows):
        raise ValueError('Ranking requires all paired latent and expression gates')
    if len({r['point']['id'] for r in rows}) != 1:
        raise ValueError('Only seeds of the same candidate can share an aggregate rank')
    lat = [r['latent'][a] for r in rows for a in ARMS]
    mmd = [r['expression'][a]['scores']['mmd_u'] for r in rows for a in ARMS]
    return (max(m['metrics']['sw'] for m in lat), -min(m['min_cosine'] for m in lat),
            float(np.mean(mmd)),rows[0]['point']['id'])


def scored(seed, point):
    row = read(ROOT/f'seed-{seed}'/point['id']/'scores.json')
    if (row['seed'],row['point'],row['protocol']) != (seed,point,SHA):
        raise ValueError('Wrong score receipt')
    return row


def finalists(p):
    primary = [scored(17,point) for point in p['grid']]
    return [r['point']['id'] for r in sorted((r for r in primary if r['passed']),key=lambda r:ranking([r]))[:3]]


def decision(p):
    top = finalists(p)
    survivors = []
    for point in p['grid']:
        if point['id'] in top:
            rows = [scored(s,point) for s in (17,23,47)]
            if all(row['passed'] for row in rows):
                survivors.append(ranking(rows))
    return dict(protocol_sha256=SHA,primary_passed=sum(scored(17,q)['passed'] for q in p['grid']),
                primary_tested=len(p['grid']),auxiliary_candidates=top,
                auxiliary_seeds_run=[23,47] if top else [],survivor_ranks=sorted(survivors),
                winner=min(survivors)[3] if survivors else None,
                status='S4-Pass' if survivors else 'S4-Fail',
                next='coordinator P2' if survivors else 'D4',
                formal_seeds_run=[],future_stages_opened=[])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['screen','replay','settle'])
    parser.add_argument('--seed',type=int,default=17)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    p = registration()
    if args.action == 'settle':
        save(ROOT/'decision.json',decision(p))
    else:
        screen_seed(p,args.seed,replay=args.action=='replay')
