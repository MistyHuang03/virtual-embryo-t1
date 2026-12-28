"""One-time export or fitting. Normal inference uses encoder_decoder.py only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy import sparse

try:
    from .encoder_decoder import _default_metadata, _read_genes, _sha256, _write_bundle, _write_json
except ImportError:
    from encoder_decoder import _default_metadata, _read_genes, _sha256, _write_bundle, _write_json


def export_existing(legacy_model, prepared, output):
    """Export the already-fitted type-weighted PCA + two-part continuous mean."""
    import torch
    import pandas as pd
    try:
        from ._training import parameter_arrays
    except ImportError:
        from _training import parameter_arrays

    source, prepared, output = Path(legacy_model), Path(prepared), Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new export directory: {output}")
    meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    if cfg["method"] != "pca_hurdle" or cfg["projection_kind"] != "type":
        raise ValueError("Export requires weighted PCA and a two-part decoder")
    if cfg["positive_bound_mode"] != "training_gene_max":
        raise ValueError("Export requires fitted per-gene expression upper bounds")
    selected = np.asarray(meta["panel_columns"], dtype=int)
    preparation = json.loads((prepared / "panels.json").read_text(encoding="utf-8"))
    if meta["genes"] != preparation["genes"] or not np.array_equal(
            selected, preparation["panels"][cfg["panel"]]):
        raise ValueError("Selection preparation does not belong to this model")
    if cfg["panel_recipe_hash"] != preparation["recipes"][cfg["panel"]]["hash"]:
        raise ValueError("Selection recipe hash differs from the fitted model")
    with np.load(source / "arrays.npz", allow_pickle=False) as values:
        arrays = {key: values[key].copy() for key in (
            "pca_mean", "pca_components", "projection_eigenvalues", "z_center", "z_scale", "positive_max")}
    state = torch.load(source / "network.pt", map_location="cpu", weights_only=True)
    arrays.update(parameter_arrays(state))
    result_meta = _default_metadata(min_positive_sd=cfg["min_positive_sd"], max_positive_sd=cfg["max_positive_sd"])
    result_meta.update(
        projection=meta["fit_info"]["type_projection"],
        preparation={k: meta["fit_info"][k] for k in
                     ("train_cells", "selected_epoch", "epochs_completed", "stop_reason")},
        source=dict(kind="exported_fitted_model", original_model=source.name, seed=cfg["seed"],
                    array_export="no refitting; continuous mean of the original decoder",
                    files_sha256={name: _sha256(source / name) for name in
                                  ("metadata.json", "arrays.npz", "network.pt", "training_moments.npz", "history.json")}))
    model = _write_bundle(output, arrays, [meta["genes"][j] for j in selected], meta["genes"], result_meta)
    evidence = output / "preparation"
    evidence.mkdir()
    details = pd.read_csv(prepared / "panel_provenance.csv", keep_default_na=False)
    details = details[details.panel == cfg["panel"]].drop(columns="panel")
    details["section"] = details.section.replace({"within_HVG": "within_variance"})
    if set(details.column) != set(selected) or len(details) != len(selected):
        raise ValueError("Incomplete selected-gene provenance")
    details.to_csv(evidence / "selected_gene_details.csv", index=False)
    for name in ("preparation_config.json", "coarse_label_map.json", "shared_core.json",
                 "quotas.json", "literature_evidence.json", "literature_evidence.csv"):
        shutil.copy2(prepared / name, evidence / name)
    _write_json(evidence / "gene_selection_summary.json", dict(
        counts=details.section.value_counts().to_dict(), original_recipe_hash=cfg["panel_recipe_hash"],
        marker_candidates_sha256=_sha256(Path(__file__).resolve().parent / "resources/marker_candidates.json")))
    return model


def load_expression(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() == ".npz":
        return sparse.load_npz(path)
    raise ValueError("Expression must be a dense .npy or scipy.sparse.save_npz .npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="export an existing fitted model")
    export.add_argument("--legacy-model", type=Path, required=True)
    export.add_argument("--prepared", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    fit = commands.add_parser("fit", help="select genes and fit a new model from prepared expression")
    fit.add_argument("--expression", type=Path, required=True)
    fit.add_argument("--genes", type=Path, required=True)
    fit.add_argument("--cells", type=Path, required=True)
    fit.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "config.json")
    fit.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "export":
        model = export_existing(args.legacy_model, args.prepared, args.out)
    else:
        import pandas as pd
        try:
            from ._selection import MatrixData, PanelConfig
            from ._training import TrainingConfig, fit_model
        except ImportError:
            from _selection import MatrixData, PanelConfig
            from _training import TrainingConfig, fit_model
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        model = fit_model(MatrixData(load_expression(args.expression), _read_genes(args.genes)),
                          pd.read_csv(args.cells, keep_default_na=False), args.out,
                          selection=PanelConfig(**cfg.get("selection", {})),
                          training=TrainingConfig(**cfg.get("training", {})),
                          excluded_genes=cfg.get("excluded_genes", ["Tfap2a"]))
    print(json.dumps(dict(model_id=model.model_id, latent_dim=model.latent_dim,
                          input_genes=model.n_input_genes, output_genes=model.n_output_genes), indent=2))


if __name__ == "__main__":
    main()
