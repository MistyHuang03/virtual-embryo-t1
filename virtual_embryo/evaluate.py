"""Score a published reference-cohort forecast on the released local E10.5 splits."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .runtime import single_thread_environment

if __name__ == "__main__":
    single_thread_environment()

from threadpoolctl import threadpool_limits
import numpy as np

from encoder_decoder_v1 import EncoderDecoder
from embryo_dynamics.metrics import T1Scorer, aggregate
from embryo_dynamics.metrics.__main__ import read_expression
from embryo_dynamics.t1_baselines import _new_run
from . import __version__
from .expression import sample_expression
from .release import ASSETS, DEFAULT_SOURCE, _manifest, _verify, current_manifest


def evaluate_runs(runs, source=DEFAULT_SOURCE, target=DEFAULT_SOURCE.with_name("E10.5_RNA.h5ad")):
    """Score paired forecasts in input order. Each split/seed/scale has one reconstruction baseline."""
    manifest = _manifest()
    encoder = EncoderDecoder.load()
    if encoder.model_id != manifest["representation_id"]:
        raise ValueError("Encoder and release must use the same representation")
    genes = list(encoder.output_genes)
    results, predictions = [], []
    for path in runs:
        run = Path(path)
        record = json.loads((run / "run.json").read_text())
        if (record["version"] not in ("1.0.0", __version__) or not record["reference_rows"]
                or record["source_sha256"] != manifest["reference_h5ad_sha256"]
                or record["representation_id"] != encoder.model_id):
            raise ValueError("Local paired scoring requires a released reference-cohort forecast")
        _verify(run / "prediction.h5ad", record["files"]["prediction.h5ad"])
        predictions.append(read_expression(run / "prediction.h5ad", genes, submitted=True))
        results.append(dict(run=record, batches={}))
    _verify(source, manifest["reference_h5ad_sha256"])
    validation = manifest["validation"]
    _verify(target, validation["target_sha256"])
    rows = ASSETS / "validation"
    for name, checksum in validation["files"].items():
        _verify(rows / name, checksum)
    reference = read_expression(source, genes, rows / "reference_rows.npy")
    legacy_batches = ("eval1", "eval2", "eval3")
    splits = {batch: rows for batch in legacy_batches}
    if any(v["run"]["version"] == __version__ for v in results):
        fresh = current_manifest()["fresh_validation"]
        folder = ASSETS / __version__ / "validation"
        for name, checksum in fresh.items():
            _verify(folder / name, checksum)
        if fresh:
            splits.update(eval4=folder, eval5=folder)
    for batch, folder in splits.items():
        truth = read_expression(target, genes, folder / f"{batch}-truth_rows.npy")
        ceiling = read_expression(target, genes, folder / f"{batch}-ceiling_rows.npy")
        scorer = T1Scorer(truth, reference, seed=validation["scorer_seed"])
        floor, top = scorer.raw(reference), scorer.raw(ceiling)
        anchors = {name: (floor[name], top[name]) for name in floor}
        z = encoder.encode(ceiling, genes)
        baselines = {}
        for result, prediction in zip(results, predictions):
            record = result["run"]
            if batch not in legacy_batches and record["version"] == "1.0.0":
                continue
            cp10k = record.get("decoder", "transfer") == "sampled" and record["cp10k"]
            key = record["seed"], cp10k
            if key not in baselines:
                rebuilt = sample_expression(encoder, z, np.random.default_rng(record["seed"]), cp10k=cp10k)
                raw = scorer.raw(rebuilt)
                baselines[key] = dict(decoder="sampled", seed=record["seed"], cp10k=cp10k,
                                      encoded_rows="ceiling", scored_rows="truth", raw=raw,
                                      nonzero_fraction=rebuilt.nnz / np.prod(rebuilt.shape),
                                      score=aggregate(raw, anchors)["score"])
            raw = scorer.raw(prediction)
            result["batches"][batch] = dict(raw=raw, floor=floor, ceiling=top,
                                             score=aggregate(raw, anchors)["score"], reconstruction=baselines[key])
    for result in results:
        batches = [result["batches"][b] for b in legacy_batches]
        if "eval4" in result["batches"]:
            result["fresh_mean_score"] = mean(result["batches"][b]["score"] for b in ("eval4", "eval5"))
            result["all_five_mean_score"] = mean(b["score"] for b in result["batches"].values())
        result["mean_score"] = mean(b["score"] for b in batches)
        result["reconstruction_mean_score"] = mean(b["reconstruction"]["score"] for b in batches)
    return results


def evaluate(run, source=DEFAULT_SOURCE, target=DEFAULT_SOURCE.with_name("E10.5_RNA.h5ad")):
    """Evaluate one published forecast and its target-stage encode/decode control."""
    return evaluate_runs([run], source, target)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for metrics.json")
    parser.add_argument("--reference-file", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target", type=Path, default=DEFAULT_SOURCE.with_name("E10.5_RNA.h5ad"))
    args = parser.parse_args()
    with _new_run(args.output) as dest, threadpool_limits(limits=1):
        result = evaluate(args.run, args.reference_file, args.target)
        (dest / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Three-batch mean score: forecast {result['mean_score']:.7f}, "
          f"E10.5 sampled reconstruction {result['reconstruction_mean_score']:.7f}")
    if "fresh_mean_score" in result:
        print(f"Prospective eval4/5 mean score {result['fresh_mean_score']:.7f}")


if __name__ == "__main__":
    main()
