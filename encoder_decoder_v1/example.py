"""Small runnable example. --demo checks shapes using synthetic expression."""

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse

try:
    from .encoder_decoder import EncoderDecoder, _read_genes
except ImportError:
    from encoder_decoder import EncoderDecoder, _read_genes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--demo", action="store_true", help="synthetic interface demonstration, not experimental results")
    inputs.add_argument("--expression", type=Path, help="dense .npy or SciPy sparse .npz")
    inputs.add_argument("--latent", type=Path, help=".npz containing Z and this model's model_id")
    parser.add_argument("--genes", type=Path, help="required for --expression; one gene ID per line")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--out", type=Path, help="optional output .npz; existing files are preserved")
    args = parser.parse_args()
    if args.out and (args.out.suffix != ".npz" or args.out.exists()):
        parser.error("--out must be a new .npz path")
    model = EncoderDecoder.load(args.model)
    extra = {}
    if args.demo:
        rng = np.random.default_rng(0)
        X = np.where(rng.random((4, model.n_input_genes)) < 0.1,
                     rng.uniform(0, 2, (4, model.n_input_genes)), 0).astype(np.float32)
        Z = model.encode(X, model.input_genes)
        print("Synthetic expression: interface demonstration only.")
    elif args.expression:
        if args.genes is None:
            parser.error("--genes is required with --expression")
        X = (sparse.load_npz(args.expression) if args.expression.suffix == ".npz"
             else np.load(args.expression, allow_pickle=False))
        Z = model.encode(X, _read_genes(args.genes))
    else:
        with np.load(args.latent, allow_pickle=False) as archive:
            if str(archive["model_id"].item()) != model.model_id:
                raise ValueError("Latent coordinates belong to a different encoder/decoder")
            Z = archive["Z"]
            for key in ("cell_ids", "stage", "time", "row_index"):
                if key in archive:
                    if archive[key].ndim != 1 or len(archive[key]) != len(Z):
                        raise ValueError(f"Latent row metadata is not aligned: {key}")
                    extra[key] = archive[key]
    X_hat = model.decode(Z)
    print(f"model_id={model.model_id}\nZ.shape={Z.shape}\nX_hat.shape={X_hat.shape}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        extra.setdefault("row_index", np.arange(len(Z)))
        np.savez_compressed(args.out, Z=Z, X_hat=X_hat, model_id=model.model_id,
                            output_genes=np.asarray(model.output_genes), **extra)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
