"""Score frozen forecasts on the fixed working halves; select only after all cells are filled."""
import csv
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse
from .metrics.__main__ import read_expression
from .metrics.t1 import T1Scorer, aggregate
from .real_t1 import CODE, checksum
from .stage4 import read, verify
from .stage5 import BATCHES, EVIDENCE, PANEL, SOURCE_ROWS, locked, now, publish
from .stage5_selection import METRICS, summarize
from .t1_baselines import _panel

TARGET = CODE/'data/E10.5_RNA.h5ad'


def forecast_paths(root, f, digest):
    paths = {}
    for j in f['jobs']:
        if j['archived']:
            path = CODE/j['archived']
        else:
            path = root/'predictions'/(j['id']+'.h5ad')
            entry = read(path.with_suffix('.json'))
            if entry['job'] != j or entry['seal'] != digest:
                raise ValueError(f'Wrong forecast receipt for {path}')
            verify(path,entry['sha256'])
        paths[j['id']] = path
    return paths


def score(root):
    f, digest = locked(root)
    paths = forecast_paths(root, f, digest)
    panel = _panel(PANEL)
    opening = root/'target-access.json'
    if not opening.exists():
        publish(opening,dict(seal=digest, opened_utc=now(), path=str(TARGET), predictions_complete=len(paths)))
    if read(opening)['seal'] != digest:
        raise ValueError('Another freeze opened the target')
    verify(TARGET, f['target_sha256'])
    for b in BATCHES:
        folder = root/b
        folder.mkdir(exist_ok=True)
        truth = read_expression(TARGET,panel,EVIDENCE/b/'truth_rows.npy')
        ceiling = read_expression(TARGET,panel,EVIDENCE/b/'ceiling_rows.npy')
        reference = read_expression(paths['copy_last'],panel,submitted=True)
        scorer = T1Scorer(truth, reference, seed=f['scorer_seed'])
        raw_floor, raw_ceil = scorer.raw(reference), scorer.raw(ceiling)
        anchors = {k:(raw_floor[k],raw_ceil[k]) for k in METRICS}
        historical = read(EVIDENCE/b/'metrics.json')['raw']
        for values,name in [(raw_floor,'copy_last'),(raw_ceil,'ceiling')]:
            np.testing.assert_allclose([values[k] for k in METRICS], [historical[name][k] for k in METRICS],
                                       rtol=1e-6,atol=1e-7)
        np.testing.assert_allclose([aggregate(v,anchors)['score'] for v in (raw_floor,raw_ceil)],[50.,100.])
        anchor_file = folder/'anchors.json'
        anchor_record = dict(seal=digest,floor=raw_floor,ceiling=raw_ceil,up=len(scorer.up),down=len(scorer.down))
        if anchor_file.exists():
            if read(anchor_file) != anchor_record:
                raise ValueError('Different scoring anchors on restart')
        else:
            publish(anchor_file,anchor_record)
        for job in f['jobs']:
            out = folder/(job['id']+'.json')
            if out.exists():
                existing = read(out)
                if (existing['seal'], existing['id'], existing['batch']) != (digest,job['id'],b):
                    raise ValueError('Mismatched score receipt')
                continue
            raw = raw_floor if job['id'] == 'copy_last' else scorer.raw(
                read_expression(paths[job['id']],panel,submitted=True))
            if job['arm'] in historical:
                np.testing.assert_allclose([raw[k] for k in METRICS], [historical[job['arm']][k] for k in METRICS],
                                           rtol=1e-6,atol=1e-7)
            evaluated = aggregate(raw,anchors)
            publish(out,dict(seal=digest,batch=b,**job,**raw,**evaluated))
        print('Scored',b,len(paths),'forecasts',flush=True)


def detection(x):
    if sparse.issparse(x):
        x = x.tocsr(copy=True)
        x.eliminate_zeros()
        counts = np.diff(x.indptr)
    else:
        counts = np.count_nonzero(x,axis=1)
    return dict(cells=len(counts),median_detected=float(np.median(counts)),
                nonzero_fraction=float(counts.sum()/np.prod(x.shape)))


def attribution():
    # Reconstruct the historical same-raw-type shift with clipping disabled.
    panel = _panel(PANEL)
    prev_file = EVIDENCE/'E8.5_working_rows.npy'
    prev_path = CODE/'data/E8.5_RNA.h5ad'
    prev = read_expression(prev_path,panel,prev_file)
    prev_meta = ad.read_h5ad(prev_path,backed='r')
    try:
        labels0 = prev_meta.obs['celltype'].to_numpy()[np.load(prev_file)]
    finally:
        prev_meta.file.close()
    ref = ad.read_h5ad(EVIDENCE/'predictions/copy_last.h5ad')
    labels1 = ref.obs['celltype'].to_numpy()
    before = np.array(ref.X.toarray(), dtype=np.float32, order='C')
    for kind in np.intersect1d(labels0,labels1):
        block = prev[labels0 == kind]
        block = np.ascontiguousarray(block.toarray() if sparse.issparse(block) else block,dtype='f4')
        mask = labels1 == kind
        last = before[mask]
        before[mask] = last + (last.mean(0) - block.mean(0))
    clipped = read_expression(EVIDENCE/'predictions/pseudobulk_shift.h5ad',panel,submitted=True)
    np.testing.assert_allclose(np.maximum(before,0),clipped,rtol=1e-6,atol=1e-6)
    result = dict(working_E85=detection(prev),working_E95=detection(ref.X),batches={})
    for b in BATCHES:
        truth = read_expression(TARGET,panel,EVIDENCE/b/'truth_rows.npy')
        scorer = T1Scorer(truth, ref.X, seed=0)
        result['batches'][b] = dict(truth=detection(truth),before_clip_DES=scorer.raw(before)['de_score'],
                                     after_clip_DES=scorer.raw(clipped)['de_score'])
    result['clipped_negative_fraction'] = float(np.count_nonzero(before < 0)/before.size)
    return result


def report(root):
    f, digest = locked(root)
    rows = []
    for b in BATCHES:
        anchors = read(root/b/'anchors.json')
        pairs = {k:(anchors['floor'][k],anchors['ceiling'][k]) for k in METRICS}
        for j in f['jobs']:
            r = read(root/b/(j['id']+'.json'))
            if r['seal'] != digest or any(r[k] != v for k,v in j.items()) or r['batch'] != b:
                raise ValueError('Score does not match frozen design')
            if aggregate(r,pairs)['score'] != r['score']:
                raise ValueError('Score does not match raw values')
            rows.append(r)
    result = summarize(rows,f['jobs'])
    result.update(seal=digest, paired_scores=len(rows), official_rows_verified=False)
    if result['attribution_required']:
        verify(TARGET,f['target_sha256'])
        result['attribution'] = attribution()
    path = root/'results.json'
    if path.exists():
        if read(path) != result:
            raise ValueError('Results differ from the prior sealed evaluation')
    else:
        publish(path,result)
    cols = ('batch','arm','id','train_seed','seed',*METRICS,'score')
    with (root/'paired-scores.tsv').open('w',newline='') as fp:
        w = csv.DictWriter(fp,fieldnames=cols,extrasaction='ignore',delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    print('Selection',result['selection'],flush=True)
