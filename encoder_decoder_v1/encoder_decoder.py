"""Fixed weighted-PCA coordinates and continuous two-part expression recovery.

Runtime dependencies: NumPy and SciPy only. Expression is already normalized
log1p expression; this module never normalizes input rows or changes gene IDs.
"""

from __future__ import annotations

import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import expit, ndtr

__all__ = ["EncoderDecoder"]

_VECTOR_KEYS = (
    "detection_bias", "positive_bias", "base_logits", "base_positive",
    "base_log_sd", "sd_adjustment", "active", "positive_support",
    "detection_support", "positive_max",
)
_ARRAY_KEYS = (
    "pca_mean", "pca_components", "projection_eigenvalues", "z_center", "z_scale",
    "detection_weight", "positive_weight", *_VECTOR_KEYS,
)


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _clean_json(value):
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return _clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean_json(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_genes(path):
    names = Path(path).read_text(encoding="utf-8-sig").splitlines()
    if not names or any(not x or x != x.strip() for x in names) or len(set(names)) != len(names):
        raise ValueError(f"Expected one unique, nonempty gene ID per line: {path}")
    return tuple(names)


def _model_id(meta, arrays, input_genes, output_genes):
    # Include both coordinate and decoder parameters. Archive location and
    # training history do not affect the identity of this fitted mapping.
    core = {k: meta[k] for k in ("schema_version", "kind", "decoder", "preprocessing")}
    core.update(input_genes=list(input_genes), output_genes=list(output_genes))
    digest = hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for key in sorted(arrays):
        value = np.asarray(arrays[key])
        value = np.ascontiguousarray(value.astype(value.dtype.newbyteorder("<"), copy=False))
        digest.update(key.encode("utf-8"))
        digest.update(str((value.shape, value.dtype.str)).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def _write_bundle(directory, arrays, input_genes, output_genes, metadata):
    """Internal preparation utility; never overwrite an existing model."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = ("metadata.json", "model.npz", "selected_genes.txt", "output_genes.txt")
    if any((directory / name).exists() for name in names):
        raise FileExistsError(f"Model files already exist in {directory}")
    if set(arrays) != set(_ARRAY_KEYS):
        raise ValueError("Unexpected or incomplete model parameter set")
    meta = dict(metadata, schema_version=1, kind="weighted_pca_two_part_continuous",
                latent_dim=int(arrays["pca_components"].shape[0]),
                n_input_genes=len(input_genes), n_output_genes=len(output_genes))
    for name, genes in (("selected_genes.txt", input_genes), ("output_genes.txt", output_genes)):
        (directory / name).write_text("\n".join(genes) + "\n", encoding="utf-8")
    np.savez_compressed(directory / "model.npz", **arrays)
    meta["model_id"] = _model_id(meta, arrays, input_genes, output_genes)
    meta["files_sha256"] = {name: _sha256(directory / name) for name in names if name != "metadata.json"}
    _write_json(directory / "metadata.json", meta)
    # Check the newly written files using exactly the runtime loader.
    return EncoderDecoder.load(directory)


def _default_metadata(*, min_positive_sd=0.1, max_positive_sd=2.0):
    return {
        "preprocessing": {
            "input_scale": "log1p of counts normalized to 10000 over all original genes",
            "additional_input_transform": "none",
            "output_scale": "same normalized log1p expression as input",
            "output_row_renormalization": False,
        },
        "decoder": {"min_positive_sd": min_positive_sd, "max_positive_sd": max_positive_sd,
                    "positive_log_mean_range": [-12.0, 3.0], "output": "continuous_mean",
                    "hard_threshold": False, "positive_upper_bound": "fitting_gene_max"},
        "coordinate_convention": "raw centered weighted-PCA scores; internal decoder standardization only",
    }


class EncoderDecoder:
    """One frozen expression -> latent -> expression mapping.

    Use load(), encode(), and decode(). Input columns are aligned by their gene
    names. encode returns raw centered scores, with shape (cells, latent_dim).
    decode also accepts future coordinates produced by an external dynamics
    model in precisely this coordinate system. No cell-type labels are needed.
    """

    @classmethod
    def load(cls, model_dir=None):
        directory = Path(model_dir) if model_dir is not None else Path(__file__).resolve().parent / "model"
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if meta.get("schema_version") != 1 or meta.get("kind") != "weighted_pca_two_part_continuous":
            raise ValueError("Unsupported model format")
        expected_files = {"model.npz", "selected_genes.txt", "output_genes.txt"}
        if set(meta.get("files_sha256", {})) != expected_files:
            raise ValueError("Incomplete model checksum manifest")
        for name, expected in meta["files_sha256"].items():
            if _sha256(directory / name) != expected:
                raise ValueError(f"Model checksum mismatch: {name}")
        inputs, outputs = _read_genes(directory / "selected_genes.txt"), _read_genes(directory / "output_genes.txt")
        with np.load(directory / "model.npz", allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in archive.files}
        if set(arrays) != set(_ARRAY_KEYS):
            raise ValueError("Unexpected or incomplete parameter arrays")
        if _model_id(meta, arrays, inputs, outputs) != meta["model_id"]:
            raise ValueError("Model identity does not match the stored mapping")
        d = _positive_integer(meta["latent_dim"], "latent_dim")
        m, g = len(inputs), len(outputs)
        if m != meta["n_input_genes"] or g != meta["n_output_genes"] or not set(inputs) <= set(outputs):
            raise ValueError("Input/output gene metadata disagree")
        expected_shapes = {k: (g,) for k in _VECTOR_KEYS}
        expected_shapes.update(pca_mean=(m,), pca_components=(d, m), projection_eigenvalues=(d,),
                               z_center=(d,), z_scale=(d,), detection_weight=(g, d), positive_weight=(g, d))
        for key, value in arrays.items():
            if value.shape != expected_shapes[key] or not np.isfinite(value).all():
                raise ValueError(f"Invalid parameter array: {key}")
        if np.any(arrays["z_scale"] <= 0) or np.any(arrays["positive_max"] < 0):
            raise ValueError("Invalid latent scales or expression upper bounds")
        for key in ("active", "positive_support", "detection_support"):
            if not np.isin(arrays[key], [0, 1]).all():
                raise ValueError(f"Invalid binary mask: {key}")
        if not np.array_equal(arrays["active"] > 0, arrays["positive_max"] > 0):
            raise ValueError("Active-gene mask and upper bounds disagree")
        decoder = meta["decoder"]
        if not 0 < decoder["min_positive_sd"] <= decoder["max_positive_sd"]:
            raise ValueError("Invalid positive-expression standard deviations")
        if decoder.get("output") != "continuous_mean" or decoder.get("hard_threshold") is not False:
            raise ValueError("This interface requires continuous recovery without hard thresholds")
        obj = cls()
        obj.model_dir, obj.metadata = directory.resolve(), meta
        obj.model_id, obj.latent_dim = meta["model_id"], d
        obj.input_genes, obj.output_genes = inputs, outputs
        obj.n_input_genes, obj.n_output_genes = m, g
        for value in arrays.values():
            value.setflags(write=False)
        obj._arrays = arrays
        return obj

    def encode(self, X, gene_names, *, batch_size=512):
        """Encode finite nonnegative expression; align columns by exact gene ID.

        X may contain all genes, selected genes only, or a superset of selected
        genes, in any order. Missing selected genes and duplicate IDs are errors.
        X is an ndarray or SciPy sparse matrix. Output is float32 (n, d).
        """
        batch_size = _positive_integer(batch_size, "batch_size")
        matrix = X.tocsr() if sparse.issparse(X) else np.asarray(X)
        if matrix.ndim != 2:
            raise ValueError("X must be a two-dimensional cell-by-gene matrix")
        names = np.asarray(gene_names, dtype=str)
        if names.ndim != 1 or matrix.shape[1] != len(names) or len(set(names)) != len(names):
            raise ValueError("gene_names must be unique and match the matrix width")
        lookup = {gene: i for i, gene in enumerate(names)}
        missing = [gene for gene in self.input_genes if gene not in lookup]
        if missing:
            raise ValueError(f"Missing {len(missing)} selected genes; examples: {missing[:8]}")
        columns = [lookup[gene] for gene in self.input_genes]
        a = self._arrays
        center = a["pca_mean"] @ a["pca_components"].T
        z = np.empty((matrix.shape[0], self.latent_dim), dtype=np.float32)
        for start in range(0, len(z), batch_size):
            part = matrix[start:start + batch_size, :][:, columns]
            if sparse.issparse(part):
                # Reindexing sparse columns can leave storage in input-column
                # order. Canonical order keeps floating-point reductions stable
                # when the caller changes only the order of gene columns.
                part.sum_duplicates()
                part.sort_indices()
            values = part.data if sparse.issparse(part) else part
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError("Selected expression must be finite and nonnegative")
            z[start:start + batch_size] = part @ a["pca_components"].T - center
        if not np.isfinite(z).all():
            raise FloatingPointError("Nonfinite encoded coordinates")
        return z

    def decode(self, Z, *, batch_size=128, return_parameters=False):
        """Recover the continuous conditional mean, without expression thresholds.

        Z must be finite (n, latent_dim) raw coordinates from this model. Output
        columns follow output_genes. return_parameters=True returns a dictionary
        with X, probability, positive_mean, positive_log_mean, positive_log_sd.
        """
        batch_size = _positive_integer(batch_size, "batch_size")
        z = np.asarray(Z, dtype=np.float32)
        if z.ndim != 2 or z.shape[1] != self.latent_dim or not np.isfinite(z).all():
            raise ValueError(f"Z must be finite with shape (n, {self.latent_dim})")
        keys = ("X", "probability", "positive_mean", "positive_log_mean", "positive_log_sd") if return_parameters else ("X",)
        result = {key: np.empty((len(z), self.n_output_genes), dtype=np.float32) for key in keys}
        a, cfg = self._arrays, self.metadata["decoder"]
        log_sd = np.clip(a["base_log_sd"] + a["sd_adjustment"] * a["positive_support"],
                         np.log(cfg["min_positive_sd"]), np.log(cfg["max_positive_sd"]))
        sd = np.exp(log_sd)
        cap = a["positive_max"]
        safe_cap = np.where(cap > 0, cap, np.float32(1))
        log_cap = np.log(safe_cap)
        for start in range(0, len(z), batch_size):
            sl = slice(start, start + batch_size)
            u = (z[sl] - a["z_center"]) / a["z_scale"]
            logits = a["base_logits"] + (u @ a["detection_weight"].T + a["detection_bias"]) * a["detection_support"]
            probability = expit(logits) * a["active"]
            mean = np.clip(a["base_positive"] + (u @ a["positive_weight"].T + a["positive_bias"]) * a["positive_support"],
                           *cfg["positive_log_mean_range"])
            positive = (np.exp(mean + np.float32(0.5) * sd**2) * ndtr((log_cap - mean - sd**2) / sd)
                        + safe_cap * ndtr((mean - log_cap) / sd))
            positive = np.where(cap > 0, np.minimum(positive, cap), np.float32(0))
            result["X"][sl] = probability * positive
            if return_parameters:
                result["probability"][sl], result["positive_mean"][sl] = probability, positive
                result["positive_log_mean"][sl] = mean
                result["positive_log_sd"][sl] = np.log(sd)
        if any(not np.isfinite(value).all() for value in result.values()):
            raise FloatingPointError("Nonfinite recovered expression")
        return result if return_parameters else result["X"]
