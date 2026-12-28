"""Module 1. Align measured expression and coarse labels in the frozen PCA space."""
from dataclasses import dataclass, replace
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse
import torch

from encoder_decoder_v1 import EncoderDecoder
from encoder_decoder_v1._selection import coarse_label
from embryo_dynamics.contracts import Snapshot
from embryo_dynamics.metrics.__main__ import align_genes


@dataclass(frozen=True)
class Cohort:
    """Expression and barcodes follow snapshot row order; columns follow decoder.output_genes."""
    snapshot: Snapshot
    expression: sparse.csr_matrix
    barcodes: np.ndarray

    def __post_init__(self):
        n = len(self.snapshot.z)
        if self.expression.shape[0] != n or self.barcodes.shape != (n,) or len(np.unique(self.barcodes)) != n:
            raise ValueError("Expected one expression row and one unique barcode per source particle")


def encode_cohort(cells: ad.AnnData, encoder: EncoderDecoder, type_vocab, *, time=1) -> Cohort:
    """Encode early-stage cells. X must already be full-panel CP10K + log1p."""
    if time not in (0, 1):
        raise ValueError("Expected time=0 (E8.5) or time=1 (E9.5)")
    if "celltype" not in cells.obs or not cells.obs_names.is_unique:
        raise ValueError("Expected obs['celltype'] and unique cell barcodes")
    labels = [coarse_label(label) for label in cells.obs["celltype"]]
    vocab = tuple(type_vocab)
    lookup = {name: index for index, name in enumerate(vocab)}
    unknown = set(labels) - set(vocab)
    if unknown:
        raise ValueError(f"Unknown coarse cell types: {sorted(unknown)}")
    matrix = cells.to_memory().X if cells.isbacked else cells.X
    x = sparse.csr_matrix(align_genes(matrix, cells.var_names, encoder.output_genes), dtype=np.float32)
    if not np.isfinite(x.data).all() or np.any(x.data < 0):
        raise ValueError("Full-panel log expression must be finite and nonnegative")
    z = encoder.encode(x, encoder.output_genes)
    snapshot = Snapshot(torch.from_numpy(z).double(), torch.tensor([lookup[k] for k in labels], dtype=torch.long),
                        time, encoder.model_id, vocab)
    return Cohort(snapshot, x, cells.obs_names.to_numpy(dtype=str))


def reference_cohort(path: Path, encoder: EncoderDecoder, type_vocab, archive: Path) -> Cohort:
    """Read the exact released cohort, verifying the archived raw coordinates against fresh encoding."""
    with np.load(archive, allow_pickle=False) as ref:
        if ref["model_id"].item() != encoder.model_id:
            raise ValueError("Reference coordinates belong to another encoder")
        data = ad.read_h5ad(path, backed="r")
        try:
            cohort = encode_cohort(data[ref["rows"]].to_memory(), encoder, type_vocab)
        finally:
            data.file.close()
        np.testing.assert_array_equal(cohort.barcodes, ref["barcodes"])
        np.testing.assert_array_equal(np.asarray(type_vocab)[cohort.snapshot.cell_type.numpy()], ref["coarse"])
        np.testing.assert_allclose(cohort.snapshot.z.numpy(), ref["z"], rtol=2e-5, atol=5e-5)
        # Re-encoding on another BLAS can differ at float32 precision. Pair using the original raw Z.
        snapshot = replace(cohort.snapshot, z=torch.from_numpy(ref["z"]).double())
    return replace(cohort, snapshot=snapshot)
