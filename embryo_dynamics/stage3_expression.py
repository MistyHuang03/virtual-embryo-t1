"""Score stage-3 checkpoints with the frozen decoder against the ordered stage-0 holdout."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from encoder_decoder_v1 import EncoderDecoder
from .diagnostics_early import load_early, NAMES
from .expression_transport import transfer_with_fixed_decoder
from .metrics.t1 import T1Scorer, _variogram
from .predict import predict
from .real_t1 import CODE, checksum, write_json
from .stage1 import STAGE0
from .stage2 import _csr_holdout, _scores, _streams
from .train import load_checkpoint


def check_expression(scores, controls, copy, truth_rate):
    raw = {
        'DES': scores['de_score'] > copy['de_score'],
        'DCS': scores['de_direction'] > copy['de_direction'],
        'MMD2': scores['mmd_u'] < copy['mmd_u'],
        'CSS_mean': scores['variogram'] <= 0.9 * controls['C'],
        'CSS_residual': scores['variogram'] <= 0.9 * controls['C_residual'],
        'nonzero': abs(scores['nonzero_fraction'] - truth_rate) <= 0.02,
    }
    return {k: bool(v) for k, v in raw.items()}


def run(data, arms, output, source_override=None, *, renormalize_target_sum=None):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    encoder = EncoderDecoder.load()
    with ExitStack() as stack, TemporaryDirectory(dir=output) as temp:
        release = json.loads((data / 'latents/manifest.json').read_text())
        observed, stages, _ = zip(
            *(load_early(data, n, i, encoder, release, stack) for i, n in enumerate(NAMES))
        )
        rows = [np.load(STAGE0 / f'{n}_holdout_rows.npy') for n in NAMES]
        for s, r in zip(stages, rows):
            np.testing.assert_array_equal(np.flatnonzero(s.split != 'train'), r)
        x, y = [_csr_holdout(a, r) for a, r in zip(observed, rows)]
        z0 = stages[0].z[rows[0]]
        truth = y.toarray(order='C')
        rate = y.count_nonzero() / np.prod(y.shape)
        del y
        scorer = T1Scorer(truth, x.toarray(order='C'), seed=0)
        copy = _scores(scorer, x)
        old = json.loads((STAGE0 / 'early_diagnostics.json').read_text())['expression']['raw']['copy_last']
        assert all(copy[k] == v for k, v in old.items())
        tmp = Path(temp)
        start_mean = np.memmap(tmp / 'start', mode='w+', dtype='f4', shape=x.shape)
        control = np.memmap(tmp / 'control', mode='w+', dtype='f4', shape=x.shape)
        for i in range(0, len(z0), 64):
            start_mean[i : i + 64] = encoder.decode(z0[i : i + 64], batch_size=64)
        meta = dict(
            renormalize_target_sum=renormalize_target_sum,
            copy=copy,
            truth_rate=rate,
            model_id=encoder.model_id,
            output_seed=17,
            score_seed=0,
            predict_seed=17,
            holdout_hashes={n: checksum(STAGE0 / f'{n}_holdout_rows.npy') for n in NAMES},
        )
        write_json(output / 'controls.json', meta)
        for arm in arms:
            path = arm if arm.is_file() else arm / 'dynamics.pt'
            model = load_checkpoint(path)
            mode = 'e85_to_e95_eval' if model.config.drift == 'prototype_uot' else 'extrapolate'
            source = stages[0].snapshot(rows[0], model.type_vocab)
            forecast = predict(model, source, [1], seed=17, mode=mode, source_type_first_day=source_override)[
                1
            ]
            z1, weight = forecast.z.numpy(), forecast.weight.numpy()
            result = transfer_with_fixed_decoder(encoder, x, z0, z1, weight, *_streams(17),
                                                 renormalize_target_sum=renormalize_target_sum)
            idx = result.source_indices
            scores = _scores(scorer, result.expression)
            for i in range(0, len(z0), 64):
                r = idx[i : i + 64]
                control[i : i + 64] = encoder.decode(z1[r], batch_size=64)
            controls = {'C': _variogram(control, truth, 0)}
            for i in range(0, len(z0), 64):
                r = idx[i : i + 64]
                control[i : i + 64] = np.maximum(0, x[r].toarray() + control[i : i + 64] - start_mean[r])
            controls['C_residual'] = _variogram(control, truth, 0)
            checks = check_expression(scores, controls, copy, rate)
            name = arm.stem if arm.is_file() else arm.parent.name + '-' + arm.name
            sums = np.asarray(result.expression.astype('f8').expm1().sum(axis=1)).ravel()
            write_json(
                output / (name + '.json'),
                dict(
                    arm=str(arm),
                    checkpoint_sha256=checksum(path),
                    source_type_first_day=model.config.source_type_first_day
                    if source_override is None
                    else source_override,
                    scores=scores,
                    median_expm1_sum=float(np.median(sums)),
                    max_sum_error=float(np.max(abs(sums - renormalize_target_sum)))
                    if renormalize_target_sum is not None else None,
                    css_controls=controls,
                    checks=checks,
                    passed=all(checks.values()),
                    ESS=result.pre_resample_ess,
                    source_indices_sha256=sha256(idx.tobytes()).hexdigest(),
                ),
            )
            print(name, scores, checks, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=CODE / 'data')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--source-type-first-day', action='store_true', default=None)
    p.add_argument('--renormalize-target-sum', type=float)
    p.add_argument('arms', type=Path, nargs='+')
    args = p.parse_args()
    run(args.data, args.arms, args.output, args.source_type_first_day,
        renormalize_target_sum=args.renormalize_target_sum)
