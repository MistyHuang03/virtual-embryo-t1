"""Score the two missing output cells for frozen v1.0.0. Early and E10.5 scoring are separate commands."""
import argparse
import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json

from virtual_embryo.runtime import single_thread_environment
single_thread_environment()
import anndata as ad
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from virtual_embryo import evaluate as ev
from virtual_embryo.release import load_model
from .early_expression_v101 import score_early
from .real_t1 import CODE, checksum, write_json

TRAINS, SEEDS = (31,53,79), (17,29,43)
BATCHES = ('eval1','eval2','eval3')
OLD = CODE/'runs/v1.0.0-e105-sampled-decoder-01'
TRANSFER = CODE/'runs/v0.8.7-ebc-eval'
MODES = [('sampled',False),('sampled',True),('transfer',False),('transfer',True)]
CELLS = [f'{d}-{int(c)}' for d,c in MODES]
METRICS = ['score','de_score','de_direction','mmd_u','variogram']


def load(path):
    return json.loads(path.read_text())


def support_and_sum(x):
    x=x.tocsr()
    x.sort_indices()
    sums=np.asarray(x.astype('f8').expm1().sum(axis=1)).ravel()
    nonzero = sums[sums>0]
    return dict(shape=list(x.shape),nnz=x.nnz, support=sha256(x.indptr.tobytes()+x.indices.tobytes()).hexdigest(),
                median=float(np.median(nonzero)),max_relative_error=float(np.max(abs(nonzero-10000))/10000))


def inspect(path):
    d=ad.read_h5ad(path,backed='r')
    try:
        return support_and_sum(d.X.to_memory())
    finally:
        d.file.close()


def check_cp(a,b):
    if not (a['support']==b['support'] and a['nnz']==b['nnz'] and abs(b['median']-10000)<=1 and b['max_relative_error']<1e-4):
        raise ValueError(f'Failed CP10K or support check: {a} {b}')


def frozen(out):
    files, audit = [], {}
    for train in TRAINS:
        for seed in SEEDS:
            label=f't{train}-s{seed}'
            old=OLD/label
            transfer=TRANSFER/'predictions'/f'Route2-B-EBC-growth-{label}'
            raw=load(old/'run.json')
            receipt=load(transfer/'receipt.json')
            sha=checksum(old/'endpoints.npz')
            assert sha==raw['files']['endpoints.npz']
            support={}
            for decoder,cp in MODES:
                new = (decoder,cp) in [('sampled',True),('transfer',False)]
                folder=out/f'{decoder}-{label}' if new else old if decoder=='sampled' else transfer
                pred=folder/'prediction.h5ad'
                if folder==transfer:
                    assert checksum(pred)==receipt['sha256']
                else:
                    record=load(folder/'run.json')
                    assert checksum(pred)==record['files']['prediction.h5ad']
                    assert sha==checksum(folder/'endpoints.npz')==record['files']['endpoints.npz']
                    assert (record['train_seed'],record['seed'],record['decoder'],record['cp10k'])==(train,seed,decoder,cp)
                support[f'{decoder}-{int(cp)}']=inspect(pred)
                if new:
                    files.append(folder)
            for d in ('sampled','transfer'):
                check_cp(support[d+'-0'],support[d+'-1'])
            audit[label]=dict(endpoint_sha256=sha,paired_expression=support)
    assert len(files)==18
    write_json(out/'fingerprints.json',audit)
    return files


def target(out):
    files=frozen(out)
    # Intercept the existing evaluator's sample call only to record conservation of each
    # matched reconstruction. Both scales are evaluated by its public paired scorer.
    original=ev.sample_expression
    baselines={}
    def audited(encoder,z,rng,*,cp10k):
        key=sha256(z.tobytes()+str(rng.bit_generator.state).encode()).hexdigest()
        result=original(encoder,z,rng,cp10k=cp10k)
        baselines.setdefault(key,{})[str(cp10k)]=support_and_sum(result)
        return result
    ev.sample_expression=audited
    try:
        scores=ev.evaluate_runs(files)
    finally:
        ev.sample_expression=original
    assert len(baselines)==9
    for v in baselines.values():
        check_cp(v['False'],v['True'])
    write_json(out/'reconstruction-qc.json',baselines)
    historical={}
    with (TRANSFER/'paired-scores.tsv').open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['arm']=='Route2-B-EBC-growth':
                historical[r['batch'],int(r['train_seed']),int(r['seed'])]={k:float(r[k]) for k in METRICS}
    rows, reconstruction=[],{}
    for result in scores:
        run=result['run']
        train,seed=run['train_seed'],run['seed']
        cell=f'{run["decoder"]}-{int(run["cp10k"])}'
        archived=load(OLD/'scores'/f't{train}-s{seed}.json')
        for b,v in result['batches'].items():
            rows.append(dict(batch=b,train=train,seed=seed,cell=cell,score=v['score'],**v['raw']))
            if cell=='sampled-1':
                reconstruction[f'{b}-s{seed}']=v['reconstruction']
                prev=archived['batches'][b]
                assert prev['floor']==v['floor'] and prev['ceiling']==v['ceiling']
                rows.append(dict(batch=b,train=train,seed=seed,cell='sampled-0',score=prev['score'],**prev['raw']))
                rows.append(dict(batch=b,train=train,seed=seed,cell='transfer-1',**historical[b,train,seed]))
    assert len(rows)==108
    summary={}
    for group,bs in [('eval1',BATCHES[:1]),('eval23',BATCHES[1:]),('all',BATCHES),('eval2',BATCHES[1:2]),('eval3',BATCHES[2:])]:
        by_cell={c:sorted((r for r in rows if r['cell']==c and r['batch'] in bs),
                          key=lambda r:(r['batch'],r['train'],r['seed'])) for c in CELLS}
        averages={c:{k:np.mean([r[k] for r in pool]) for k in METRICS} for c,pool in by_cell.items()}
        effects={}
        for i,j in combinations(CELLS,2):
            diff=np.array([v['score']-w['score'] for v,w in zip(by_cell[j],by_cell[i])])
            effects[f'{j} minus {i}']=dict(positive=int(sum(diff>0)),n=len(diff),mean=diff.mean(),min=diff.min(),max=diff.max())
        a,b,c,d=[averages[k]['score'] for k in CELLS]
        summary[group]=dict(cells=averages,paired=effects,cp_main=((b-a)+(d-c))/2,
                            transfer_main=((c-a)+(d-b))/2,interaction=(d-c)-(b-a))
    best=max(CELLS,key=lambda c:summary['all']['cells'][c]['score'])
    norm=all(summary[g]['cells']['sampled-1']['score']>summary[g]['cells']['sampled-0']['score'] for g in ('eval23','all'))
    dual=summary['all']['cells']['transfer-1']['score']-summary['all']['cells']['sampled-1']['score']>.25
    write_json(out/'scores.json',dict(rows=rows,summary=summary,reconstruction=reconstruction,
               reconstruction_mean=np.mean([v['score'] for v in reconstruction.values()]),
               strongest=best,sampled_cp10k=norm,dual=bool(dual)))
    print('target',best,summary['all']['cells'],flush=True)


def report(out):
    data=load(out/'scores.json')
    early=load(out/'early.json')
    assert len(early['models'])==3
    summary=data['summary']
    cols=['eval1','eval23','all']
    lines=['# v1.0.0 冻结终点输出消融','', '| 解码与 CP10K | eval1 | eval2/3 | 三批平均 | DES | DCS | MMD² | CSS |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for c in CELLS:
        vals=[summary[g]['cells'][c]['score'] for g in cols]+[summary['all']['cells'][c][k] for k in METRICS[1:]]
        lines.append('| '+c+' | '+' | '.join(f'{v:.5f}' for v in vals)+' |')
    lines+=['',f'最强输出为 {data["strongest"]}。归一化重建三批均分 {data["reconstruction_mean"]:.4f}，原始尺度为 72.40。','',
            '| 三批分组 | CP10K 主效应 | 迁移解码主效应 | 交互效应 |','| --- | ---: | ---: | ---: |']
    for g in cols:
        s=summary[g]
        lines.append(f'| {g} | {s["cp_main"]:.4f} | {s["transfer_main"]:.4f} | {s["interaction"]:.4f} |')
    lines+=['','18 份新增终点文件的 SHA-256 全部与原始封存相同。对每种解码器，开启归一化前后的非零位置逐行相同。归一化预测与 9 份重建均通过逐行总量检查。','',
            '| 训练种子 | sampled 原尺度 | sampled CP10K | transfer 原尺度 | transfer CP10K |','| --- | ---: | ---: | ---: | ---: |']
    for k,v in early['models'].items():
        lines.append('| '+k+' | '+' | '.join(f'{sum(v[c]["checks"].values())}/6' for c in CELLS)+' |')
    lines+=['','每种设定的逐批原值、27 对胜率、配对极值与三批的主效应在 scores.json。每个种子的早检在 early.json。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['target','early','report'])
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if args.action=='early':
            models=[load_model(s) for s in TRAINS]
            score_early({str(s):(m.dynamics,m.calibration,m.gamma) for s,m in zip(TRAINS,models)},MODES,args.output/'early.json')
        elif args.action=='target':
            target(args.output)
        else:
            report(args.output)
