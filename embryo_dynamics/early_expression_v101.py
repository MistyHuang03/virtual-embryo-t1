"""Paired early expression checks with identical ancestry and CSS controls across output arms."""
from contextlib import ExitStack
from pathlib import Path
import json

import numpy as np
from threadpoolctl import threadpool_limits

from encoder_decoder_v1 import EncoderDecoder
from virtual_embryo.calibration import calibrate
from virtual_embryo.expression import recover_expression
from virtual_embryo.representation import Cohort
from .diagnostics_early import NAMES, load_early
from .metrics.t1 import T1Scorer, _variogram
from .predict import predict
from .real_t1 import CODE, checksum, write_json
from .stage1 import STAGE0
from .stage2 import _csr_holdout, _scores, _streams
from .stage3_expression import check_expression


def score_early(models, modes, output):
    """models maps a run name to (dynamics, calibration or None, gamma)."""
    encoder = EncoderDecoder.load()
    data = CODE / 'data'
    release = json.loads((data/'latents/manifest.json').read_text())
    with ExitStack() as stack, threadpool_limits(limits=1):
        observations, stages, inputs = zip(*(load_early(data,n,i,encoder,release,stack) for i,n in enumerate(NAMES)))
        rows = [np.load(STAGE0/f'{n}_holdout_rows.npy') for n in NAMES]
        for s,r in zip(stages,rows):
            np.testing.assert_array_equal(np.flatnonzero(s.split!='train'),r)
        x,y = [_csr_holdout(obs,r) for obs,r in zip(observations,rows)]
    truth = y.toarray(order='C')
    rate = y.nnz / np.prod(y.shape)
    del y
    scorer = T1Scorer(truth,x.toarray(order='C'),seed=0)
    copy = _scores(scorer,x)
    old = json.loads((STAGE0/'early_diagnostics.json').read_text())['expression']['raw']['copy_last']
    assert all(copy[k]==v for k,v in old.items())
    vocab = next(iter(models.values()))[0].type_vocab
    source = stages[0].snapshot(rows[0],vocab)
    cohort = Cohort(source,x,stages[0].barcodes[rows[0]])
    results = {}
    for name,(model,calibration,gamma) in models.items():
        pred = predict(model,source,[1],seed=17)[1]
        if calibration is not None:
            pred = calibrate(source,pred,calibration,gamma=gamma)
        paired = {}
        for mode,cp in modes:
            resample, transfer = _streams(17)
            rng = np.random.default_rng(17) if mode=='sampled' else transfer
            result = recover_expression(encoder,cohort,pred,resample,rng,decoder=mode,cp10k=cp)
            if not paired:
                index = result.source_indices
                # Both baselines use the same resampled rows and the same endpoint.
                control = np.empty(x.shape,dtype='f4')
                for i in range(0,len(index),64):
                    idx=index[i:i+64]
                    control[i:i+64] = encoder.decode(pred.z.numpy()[idx],batch_size=64)
                css = {'C':_variogram(control,truth,0)}
                for i in range(0,len(index),64):
                    idx=index[i:i+64]
                    control[i:i+64] = np.maximum(0,x[idx].toarray()+control[i:i+64]-encoder.decode(source.z.numpy()[idx],batch_size=64))
                css['C_residual']=_variogram(control,truth,0)
                del control
            np.testing.assert_array_equal(result.source_indices,index)
            scores = _scores(scorer,result.expression)
            checks = check_expression(scores,css,copy,rate)
            paired[f'{mode}-{int(cp)}']=dict(scores=scores, checks=checks, passed=all(checks.values()),
                                            css_controls=css, ESS=result.pre_resample_ess)
        results[name]=paired
        write_json(output,dict(models=results,copy=copy,truth_rate=rate,inputs=inputs,
                               holdout_hashes={n:checksum(STAGE0/f'{n}_holdout_rows.npy') for n in NAMES},
                               predict_seed=17,output_seed=17,score_seed=0))
        print('early',name,{k:sum(v['checks'].values()) for k,v in paired.items()},flush=True)
    return results
