"""Load portable forecast parameters and the shared reference cohort."""
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np

from encoder_decoder_v1 import EncoderDecoder
from embryo_dynamics.train import FitConfig, FittedDynamics, load_checkpoint
from . import __version__
from .calibration import Calibration
from .representation import reference_cohort

ASSETS = Path(__file__).resolve().parent / "assets"
DEFAULT_SOURCE = ASSETS.parents[1] / "data/E9.5_RNA.h5ad"


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def _verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"File checksum differs from release manifest: {path}")


def _manifest():
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    if manifest["version"] != "1.0.0":
        raise ValueError("Incompatible model bundle")
    return manifest


@dataclass(frozen=True)
class ForecastModel:
    encoder: EncoderDecoder
    dynamics: FittedDynamics
    calibration: Calibration | None
    gamma: float = .5
    profile: str = "1.0.0"
    terminal_delta: np.ndarray | None = None


def training_config(seed=53) -> FitConfig:
    return FitConfig(seed=seed, **_manifest()["motion_config"])


def load_model(train_seed=53, branch="growth") -> ForecastModel:
    """Load the historical 1.0.0 model used by sealed experiments."""
    manifest = _manifest()
    key = f"{train_seed}-{branch}"
    if key not in manifest["branches"]:
        raise ValueError(f"Use one of the qualified branches: {', '.join(manifest['branches'])}")
    hashes = manifest["branches"][key]
    folder = ASSETS / key
    _verify(folder / "prior.pt", hashes["prior"])
    _verify(folder / "fit.json", hashes["fit"])
    motion = load_checkpoint(folder / "prior.pt")
    fit = json.loads((folder / "fit.json").read_text())
    encoder = EncoderDecoder.load()
    if (fit["prior"]["sha256"] != hashes["prior"] or fit["arm"] != branch or fit["seed"] != train_seed
            or motion.config.seed != train_seed or (motion.growth is not None) != (branch == "growth")
            or encoder.model_id != manifest["representation_id"] or encoder.model_id != motion.representation_id):
        raise ValueError("Encoder, dynamics and calibration must belong to the same released branch")
    return ForecastModel(encoder, motion, Calibration.from_stats(fit["stats"]), manifest["gamma"])


def current_manifest():
    bundle = ASSETS / __version__ / "manifest.json"
    manifest = json.loads(bundle.read_text())
    if manifest["version"] != __version__ or manifest["winner"] not in ("M1", "C0"):
        raise ValueError("Invalid moving-center release manifest")
    return manifest


def load_forecast_model(train_seed=53, branch="growth", *, profile=None) -> ForecastModel:
    """Load the current moving-center forecast or the published 1.0.0 compatibility profile."""
    if profile == "1.0.0":
        return load_model(train_seed, branch)
    if profile not in (None, __version__) or branch not in ("growth", "zero"):
        raise ValueError("Unknown forecast profile or growth branch")
    manifest = current_manifest()
    if str(train_seed) not in manifest["seeds"]:
        raise ValueError(f"Unknown training seed {train_seed}")
    files = manifest["seeds"][str(train_seed)]
    folder = ASSETS / __version__ / str(train_seed)
    _verify(folder / "prior.pt", files["prior"])
    dynamics = load_checkpoint(folder / "prior.pt")
    encoder = EncoderDecoder.load()
    if (encoder.model_id != manifest["representation_id"] or encoder.model_id != dynamics.representation_id
            or dynamics.config.seed != train_seed or dynamics.growth is None
            or dynamics.config.dissipative_center_mode != "moving"):
        raise ValueError("Incompatible moving-center model or coordinates")
    delta = None
    if branch == "zero":
        dynamics = replace(dynamics, growth=None)
    elif manifest["winner"] == "M1":
        _verify(folder / "terminal.json", files["terminal"])
        params = json.loads((folder / "terminal.json").read_text())
        delta = np.asarray(params["delta"], dtype=np.float64)
        if (tuple(params["vocab"]) != dynamics.type_vocab or delta.shape != (len(dynamics.type_vocab), encoder.latent_dim)
                or not np.isfinite(delta).all() or np.linalg.norm(delta, axis=1).max() > params["cap"] + 1e-10):
            raise ValueError("Invalid class translations")
    return ForecastModel(encoder, dynamics, None, gamma=0., profile=__version__, terminal_delta=delta)


def load_reference(model: ForecastModel, path=DEFAULT_SOURCE):
    manifest = _manifest()
    archive = ASSETS / "reference.npz"
    _verify(path, manifest["reference_h5ad_sha256"])
    # The public distribution omits the per-cell cache. Rebuild the same
    # ordered cohort from the verified external file and published row IDs.
    if not archive.exists():
        import anndata as ad
        from .representation import encode_cohort
        row_path = ASSETS / "validation/reference_rows.npy"
        _verify(row_path, manifest["validation"]["files"]["reference_rows.npy"])
        rows = np.load(row_path, allow_pickle=False)
        cells = ad.read_h5ad(path, backed="r")
        try:
            selected = cells[rows].to_memory()
        finally:
            cells.file.close()
        return encode_cohort(selected, model.encoder, model.dynamics.type_vocab)
    _verify(archive, manifest["reference_npz_sha256"])
    return reference_cohort(path, model.encoder, model.dynamics.type_vocab, archive)


def _load_early_pair(model: ForecastModel, folder, *, holdout):
    import numpy as np
    from embryo_dynamics.real_t1 import Stage

    hashes = _manifest()["training_latents"]
    snapshots = []
    for time, stage in enumerate(("E8.5", "E9.5")):
        path = Path(folder) / f"{stage}_latents.npz"
        _verify(path, hashes[path.name])
        with np.load(path, allow_pickle=False) as data:
            if data["model_id"].item() != model.encoder.model_id:
                raise ValueError(f"{stage} belongs to another encoder")
            cells = Stage(data["Z"], data["celltype_coarse"], data["split"],
                          data["barcodes"], time, model.encoder.model_id)
            rows = cells.split != "train" if holdout else cells.split == "train"
            snapshots.append(cells.snapshot(rows, model.dynamics.type_vocab))
    return tuple(snapshots)


def load_training_pair(model: ForecastModel, folder=DEFAULT_SOURCE.parent / "latents"):
    """Read the released train rows from E8.5 and E9.5 in original order."""
    return _load_early_pair(model, folder, holdout=False)


def load_holdout_pair(model: ForecastModel, folder=DEFAULT_SOURCE.parent / "latents"):
    """Read the formal stage-0 holdout (validation plus test) from each early stage."""
    return _load_early_pair(model, folder, holdout=True)
