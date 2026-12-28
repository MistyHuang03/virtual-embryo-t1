"""Generate one E10.5 forecast and publish it to a new run directory."""
import argparse
import json
from pathlib import Path
import platform

from . import __version__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--input", type=Path, help="custom measured E9.5 H5AD; encode all rows")
    sources.add_argument("--reference-file", type=Path, help="relocated original E9.5 H5AD; use released rows")
    parser.add_argument("--train-seed", type=int, choices=(31, 53, 79), default=53)
    parser.add_argument("--seed", type=int, default=17, help="output seed")
    parser.add_argument("--profile", choices=(__version__, "1.0.0"), default=None,
                        help="forecast bundle, with 1.0.0 available for reproducibility")
    parser.add_argument("--branch", choices=("growth", "zero"), default="growth")
    parser.add_argument("--calibration", choices=("full", "shift", "scale", "none"), default="full")
    parser.add_argument("--equal-weights", action="store_true", help="use equal weights only for output resampling")
    parser.add_argument("--decoder", choices=("sampled", "transfer"), default="sampled",
                        help="sample expression at endpoints (default), or reproduce source-expression transfer")
    parser.add_argument("--cp10k", action=argparse.BooleanOptionalAction, default=None,
                        help="rescale each output in linear space (on by default in 1.1.0)")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    from .runtime import single_thread_environment

    single_thread_environment()
    import anndata as ad
    import numpy as np
    from threadpoolctl import threadpool_limits
    import torch

    from embryo_dynamics.expression_transport import write_transfer_h5ad
    from embryo_dynamics.t1_baselines import _new_run
    from .release import DEFAULT_SOURCE, digest, load_forecast_model, load_reference
    from .representation import encode_cohort
    from .pipeline import forecast
    from .expression import output_cp10k

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with _new_run(args.output) as work, threadpool_limits(limits=1):
        profile = args.profile
        if profile is None and args.calibration in ("shift", "scale"):
            profile = "1.0.0"
        model = load_forecast_model(args.train_seed, args.branch, profile=profile)
        path = args.input or args.reference_file or DEFAULT_SOURCE
        if args.input:
            cells = ad.read_h5ad(path)
            cohort = encode_cohort(cells, model.encoder, model.dynamics.type_vocab)
        else:
            cohort = load_reference(model, path)
        cp10k = True if args.cp10k is None and model.profile != "1.0.0" else output_cp10k(args.decoder, args.cp10k)
        result = forecast(model, cohort, seed=args.seed, calibration=args.calibration,
                          equal_weights=args.equal_weights, decoder=args.decoder, cp10k=cp10k)
        write_transfer_h5ad(work / "prediction.h5ad", result.output, model.encoder.output_genes,
                            cohort.barcodes, "E9.5")
        np.savez_compressed(work / "endpoints.npz", prior_z=result.prior.z.numpy(),
                            z=result.endpoint.z.numpy(), weight=result.endpoint.weight.numpy(),
                            type_probs=result.endpoint.type_probs.numpy(), barcodes=cohort.barcodes,
                            type_vocab=np.asarray(model.dynamics.type_vocab))
        manifest = dict(version=model.profile, software_version=__version__, python=platform.python_version(), train_seed=args.train_seed,
                        branch=args.branch, seed=args.seed, calibration=args.calibration,
                        gamma=model.gamma, terminal_shift=bool(model.terminal_delta is not None and args.calibration == "full"),
                        equal_weights=args.equal_weights, decoder=args.decoder, cp10k=cp10k,
                        source=str(path.resolve()), source_sha256=digest(path), reference_rows=args.input is None,
                        representation_id=model.encoder.model_id, shape=list(result.output.expression.shape),
                        pre_resample_ess=result.output.pre_resample_ess,
                        files={name: digest(work / name) for name in ("prediction.h5ad", "endpoints.npz")})
        (work / "run.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(args.output / "prediction.h5ad")


if __name__ == "__main__":
    main()
