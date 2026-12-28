"""Apply the unchanged stage3_expression measurements to one locked pair, including failed latent pairs."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse
from encoder_decoder_v1 import EncoderDecoder
from .diagnostics_early import load_early
from .expression_transport import transfer_with_fixed_decoder
from .metrics.t1 import T1Scorer, _variogram
from .route5_protocol import ARMS, CODE, ROOT, STAGE0, STAGES, expected_input, read
from .stage2 import _csr_holdout, _scores, _streams
from .stage3_expression import check_expression


def expression_pair(gate, forecasts, protocol, replay=False):
    decoder = EncoderDecoder.load()
    if decoder.model_id != gate.x.representation_id or decoder.model_id != gate.y.representation_id:
        raise ValueError('Incompatible frozen encoder/decoder')
    release = read(CODE/'data/latents/manifest.json')
    with ExitStack() as stack, TemporaryDirectory(dir=ROOT) as temp:
        matrices, source_rows = [], None
        for i, (name, snapshot) in enumerate(zip(STAGES, (gate.x, gate.y))):
            path = CODE/f'data/{name}_RNA.h5ad'
            expected_input(path, protocol)
            observed, stage, _ = load_early(CODE/'data', name, i, decoder, release, stack)
            rows = np.load(STAGE0/f'{name}_holdout_rows.npy', allow_pickle=False)
            np.testing.assert_array_equal(rows, np.flatnonzero(stage.split != 'train'))
            np.testing.assert_array_equal(stage.z[rows], snapshot.z.numpy())
            np.testing.assert_array_equal(stage.types[rows], np.asarray(snapshot.type_vocab)[snapshot.cell_type.numpy()])
            matrices.append(_csr_holdout(observed, rows))
            if i == 0:
                source_rows = rows
        x, y = matrices
        truth = y.toarray(order='C')
        rate = float(y.count_nonzero() / np.prod(y.shape))
        scorer = T1Scorer(truth, x.toarray(order='C'), seed=0)
        copy = _scores(scorer, x)
        start = gate.x.z.numpy().astype(np.float32)
        start_mean = np.memmap(Path(temp)/'start', dtype='f4', mode='w+', shape=x.shape)
        control = np.memmap(Path(temp)/'control', dtype='f4', mode='w+', shape=x.shape)
        for i in range(0, len(start), 64):
            start_mean[i:i+64] = decoder.decode(start[i:i+64], batch_size=64)
        results = {}
        for arm in ARMS:
            end, mass = forecasts[arm].z.numpy(), forecasts[arm].weight.numpy()
            result = transfer_with_fixed_decoder(decoder, x, start, end, mass, *_streams(17),
                                                 renormalize_target_sum=10000.)
            idx = result.source_indices
            csr_file = ROOT/f'early-{arm}-expression.npz'
            rows_file = ROOT/f'early-{arm}-ancestry.npz'
            if replay:
                original = sparse.load_npz(csr_file)
                for field in ('data', 'indices', 'indptr'):
                    np.testing.assert_array_equal(getattr(result.expression, field), getattr(original, field))
                assert original.shape == result.expression.shape
                with np.load(rows_file, allow_pickle=False) as a:
                    np.testing.assert_array_equal(a['source_index'], idx)
                    np.testing.assert_array_equal(a['archive_row'], source_rows[idx])
            else:
                sparse.save_npz(csr_file, result.expression)
                np.savez_compressed(rows_file, source_index=idx, archive_row=source_rows[idx])
            scores = _scores(scorer, result.expression)
            for i in range(0, len(idx), 64):
                r = idx[i:i+64]
                control[i:i+64] = decoder.decode(end[r], batch_size=64)
            controls = {'C': _variogram(control, truth, 0)}
            for i in range(0, len(idx), 64):
                r = idx[i:i+64]
                control[i:i+64] = np.maximum(0, x[r].toarray() + control[i:i+64] - start_mean[r])
            controls['C_residual'] = _variogram(control, truth, 0)
            checks = check_expression(scores, controls, copy, rate)
            sums = np.asarray(result.expression.astype('f8').expm1().sum(axis=1)).ravel()
            results[arm] = dict(scores=scores, checks=checks, passed=all(checks.values()),
                                copy=copy, truth_rate=rate, css_controls=controls,
                                cp10k_median=float(np.median(sums)), cp10k_max_error=float(np.max(abs(sums-10000))),
                                output_seed=17, score_seed=0, decoder_id=decoder.model_id, ess=result.pre_resample_ess)
            print('Replay' if replay else 'Screen', 'expression', arm, checks, flush=True)
        return results
