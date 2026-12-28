"""Stage 3 expression evaluation on a paired, latent-qualified Route 4 forecast."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from encoder_decoder_v1 import EncoderDecoder
from .diagnostics_early import load_early
from .expression_transport import transfer_with_fixed_decoder
from .metrics.t1 import T1Scorer, _variogram
from .route4_fit import array_sha
from .route4_protocol import ARMS, CODE, ROOT, STAGE0, STAGES, check_path, read
from .stage2 import _csr_holdout, _scores, _streams
from .stage3_expression import check_expression


def score_pair(gate, forecasts, latent):
    if set(latent) != set(ARMS) or not all(latent[a]['passed'] for a in ARMS):
        raise ValueError('Both latent gates required before opening early expression')
    encoder = EncoderDecoder.load()
    if encoder.model_id != gate.x.representation_id or encoder.model_id != gate.y.representation_id:
        raise ValueError('Encoder coordinate identity mismatch')
    release = read(CODE/'data/latents/manifest.json')
    with ExitStack() as stack, TemporaryDirectory(dir=ROOT) as temp:
        observed = []
        for i, (name, snapshot) in enumerate(zip(STAGES, (gate.x, gate.y))):
            # Also check the native HDF5 filename before calling backed AnnData.
            check_path((CODE/f'data/{name}_RNA.h5ad').resolve())
            data, stage, _ = load_early(CODE/'data', name, i, encoder, release, stack)
            rows = np.load(STAGE0/f'{name}_holdout_rows.npy', allow_pickle=False)
            np.testing.assert_array_equal(rows, np.flatnonzero(stage.split != 'train'))
            np.testing.assert_array_equal(stage.z[rows], snapshot.z.numpy())
            observed.append(_csr_holdout(data, rows))
        x, y = observed
        truth = y.toarray(order='C')
        rate = float(y.count_nonzero() / np.prod(y.shape))
        scorer = T1Scorer(truth, x.toarray(order='C'), seed=0)
        copy = _scores(scorer, x)
        # Match Stage 3 exactly: Stage.z from the frozen archive is float32.
        start = gate.x.z.numpy().astype(np.float32)
        start_mean = np.memmap(Path(temp)/'start', dtype='f4', mode='w+', shape=x.shape)
        control = np.memmap(Path(temp)/'control', dtype='f4', mode='w+', shape=x.shape)
        for i in range(0, len(start), 64):
            start_mean[i:i+64] = encoder.decode(start[i:i+64], batch_size=64)
        results = {}
        for arm in ARMS:
            end, weights = forecasts[arm].z.numpy(), forecasts[arm].weight.numpy()
            result = transfer_with_fixed_decoder(encoder, x, start, end, weights, *_streams(17),
                                                 renormalize_target_sum=10000.)
            scores = _scores(scorer, result.expression)
            idx = result.source_indices
            if array_sha(idx) != latent[arm]['resample_indices_sha256']:
                raise ValueError('Expression and latent source indices differ')
            for i in range(0, len(idx), 64):
                r = idx[i:i+64]
                control[i:i+64] = encoder.decode(end[r], batch_size=64)
            controls = {'C': _variogram(control, truth, 0)}
            for i in range(0, len(idx), 64):
                r = idx[i:i+64]
                control[i:i+64] = np.maximum(0, x[r].toarray() + control[i:i+64] - start_mean[r])
            controls['C_residual'] = _variogram(control, truth, 0)
            checks = check_expression(scores, controls, copy, rate)
            sums = np.asarray(result.expression.astype('f8').expm1().sum(axis=1)).ravel()
            results[arm] = dict(scores=scores, checks=checks, passed=all(checks.values()),
                                failed=[k for k,v in checks.items() if not v], copy=copy,
                                truth_rate=rate, css_controls=controls, decoder_id=encoder.model_id,
                                output_seed=17, score_seed=0, cp_target=10000.,
                                median_expm1_sum=float(np.median(sums)),
                                max_sum_error=float(np.abs(sums-10000.).max()),
                                checkpoint_sha256=latent[arm]['checkpoint_sha256'],
                                source_indices_sha256=array_sha(idx), ess=result.pre_resample_ess)
        return results
