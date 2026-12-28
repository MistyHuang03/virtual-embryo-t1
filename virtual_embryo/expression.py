"""Module 4. Sample a full expression profile at each selected endpoint."""
from typing import Literal

import numpy as np
from scipy import sparse

from encoder_decoder_v1 import EncoderDecoder
from embryo_dynamics.contracts import Prediction
from embryo_dynamics.expression_transport import (ExpressionTransfer, _normalized_weights, _project_row,
                                                 systematic_resample_indices, transfer_with_fixed_decoder)
from .representation import Cohort


DecoderMode = Literal["sampled", "transfer"]


def output_cp10k(decoder: DecoderMode, cp10k: bool | None) -> bool:
    if decoder not in ("sampled", "transfer"):
        raise ValueError("decoder must be sampled or transfer")
    return decoder == "transfer" if cp10k is None else cp10k


def sample_expression(encoder: EncoderDecoder, z, rng, *, cp10k=False):
    """Draw detections, then capped positive expression at the supplied raw PCA coordinates.

    All uniforms precede all normals in cell-major, gene-major order, as in the
    original E10.5 reconstruction program. Only detected entries survive each block.
    """
    z = np.asarray(z)
    if z.ndim != 2 or z.shape[1] != encoder.latent_dim or not len(z):
        raise ValueError("Expected a nonempty matrix of decoder coordinates")
    n_genes = len(encoder.output_genes)
    cap = encoder._arrays["positive_max"]
    log_cap = np.log(np.maximum(cap, 1e-12))
    blocks, deviations = [], []
    for start in range(0, len(z), 64):
        block = z[start:start + 64]
        params = encoder.decode(block, batch_size=64, return_parameters=True)
        p = params["probability"]
        row, col = np.nonzero(rng.random(p.shape) < p)
        indptr = np.r_[0, np.cumsum(np.bincount(row, minlength=len(block)))]
        means = params["positive_log_mean"][row, col]
        blocks.append(sparse.csr_matrix((means, col, indptr), shape=(len(block), n_genes)))
        deviations.append(np.exp(params["positive_log_sd"][row, col]))
        del params, p

    for block, sd in zip(blocks, deviations):
        log_draw = block.data + sd * rng.standard_normal(block.nnz)
        col = block.indices
        block.data[:] = np.minimum(np.exp(np.minimum(log_draw, log_cap[col])), cap[col])
        if cp10k:
            for left, right in zip(block.indptr[:-1], block.indptr[1:]):
                _project_row(block.data[left:right], 10000.)
        block.eliminate_zeros()
    return sparse.vstack(blocks, format="csr")


def recover_expression(encoder: EncoderDecoder, cohort: Cohort, endpoint: Prediction,
                       resample_rng, transfer_rng, *, equal_weights=False, decoder: DecoderMode="sampled",
                       cp10k=None) -> ExpressionTransfer:
    """Return full-panel CSR expression, source row indices and pre-resampling ESS."""
    source = cohort.snapshot
    if (encoder.model_id != source.representation_id or endpoint.representation_id != encoder.model_id
            or source.type_vocab != endpoint.type_vocab or endpoint.time != source.time + 1
            or endpoint.z.shape != source.z.shape):
        raise ValueError("Decoder, source and one-day endpoint must use the same coordinates and cohort")
    weights = endpoint.weight.numpy()
    if equal_weights:
        weights = np.ones_like(weights)
    cp10k = output_cp10k(decoder, cp10k)
    if decoder == "sampled":
        w = _normalized_weights(weights)
        indices = systematic_resample_indices(weights, len(w), resample_rng)
        expression = sample_expression(encoder, endpoint.z.numpy()[indices], transfer_rng, cp10k=cp10k)
        return ExpressionTransfer(expression, indices, float(1 / (w @ w)))
    return transfer_with_fixed_decoder(encoder, cohort.expression, source.z.numpy(), endpoint.z.numpy(),
                                       weights, resample_rng, transfer_rng, positive_mode="sample",
                                       renormalize_target_sum=10_000. if cp10k else None)
