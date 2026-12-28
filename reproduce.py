"""Reproduce the local static-vs-SDE comparison with the v1.1.0 weights."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from virtual_embryo.runtime import single_thread_environment

if __name__ == "__main__":
    single_thread_environment()

import anndata as ad
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from embryo_dynamics.metrics.__main__ import read_expression
from embryo_dynamics.metrics.t1 import T1Scorer, T1_WEIGHTS, aggregate
from encoder_decoder_v1._selection import coarse_label
from virtual_embryo import __version__, load_model
from virtual_embryo.expression import sample_expression
from virtual_embryo.pipeline import forecast
from virtual_embryo.release import ASSETS, _manifest, _verify, current_manifest, load_reference

ROOT = Path(__file__).resolve().parent
TRAIN_SEEDS = (31, 53, 79)
OUTPUT_SEEDS = (17, 29, 43)
E85_SHA = "8eab2d0ccaa89f92861b09816b76b6a731b8ed6b5995e4af196d9ed8ff76e504"


def write_json(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write("\n")


def predictions(cohort, encoder):
    """All predictions are generated before the evaluation target is opened."""
    if __version__ != "1.1.0" or current_manifest()["winner"] != "C0":
        raise ValueError("This report requires version 1.1.0 and the C0 checkpoint.")
    z = cohort.snapshot.z.numpy()
    if len(z) != 1706:
        raise ValueError("Unexpected reference cohort size")
    static = {s: sample_expression(encoder, z, np.random.default_rng(s), cp10k=True)
              for s in OUTPUT_SEEDS}
    dynamic, fractions = {}, {}
    sample = None
    for t in TRAIN_SEEDS:
        model = load_model(train_seed=t)
        if model.encoder.model_id != encoder.model_id:
            raise ValueError("Mismatched encoder")
        for s in OUTPUT_SEEDS:
            result = forecast(model, cohort, seed=s)
            p = result.endpoint
            w = p.weight.numpy()
            np.testing.assert_allclose(w.sum(), 1.0, atol=1.e-10)
            dynamic[t, s] = result.output.expression
            fractions[t, s] = w @ p.type_probs.numpy()
            if (t, s) == (53, 17):
                sample = (p.z.numpy()[:, :2].copy(), w.copy())
            print(f"Generated {t}/{s}", flush=True)
    return static, dynamic, fractions, sample


def read_labels(path, rows=None):
    cells = ad.read_h5ad(path, backed="r")
    try:
        values = cells.obs["celltype"].to_numpy()
        return np.asarray([coarse_label(s) for s in (values if rows is None else values[rows])])
    finally:
        cells.file.close()


def training_fraction(path, stage):
    rows = np.load(ROOT / "splits" / f"{stage}-train.npy", allow_pickle=False)
    return float(np.mean(read_labels(path, rows) == "SV-CM"))


def projection(target, encoder):
    cells = ad.read_h5ad(target, backed="r")
    try:
        return np.vstack([encoder.encode(cells[i:i + 1024].to_memory().X, cells.var_names)[:, :2]
                          for i in range(0, len(cells), 1024)])
    finally:
        cells.file.close()


def batch_rows():
    v = _manifest()["validation"]
    for n in range(1, 6):
        name = f"eval{n}"
        folder, hashes = ((ASSETS / "validation", v["files"]) if n <= 3 else
                          (ASSETS / __version__ / "validation", current_manifest()["fresh_validation"]))
        truth, ceiling = [folder / f"{name}-{part}_rows.npy" for part in ("truth", "ceiling")]
        for path in (truth, ceiling):
            _verify(path, hashes[path.name])
        yield name, truth, ceiling


def evaluate(out, target, reference, genes, static, dynamic):
    """Use one scorer per batch, with all seeds and both arms sharing its anchors."""
    rows = []
    for name, truth_file, ceiling_file in batch_rows():
        truth = read_expression(target, genes, truth_file)
        ceiling = read_expression(target, genes, ceiling_file)
        scorer = T1Scorer(truth, reference, seed=_manifest()["validation"]["scorer_seed"])
        lo, hi = scorer.raw(reference), scorer.raw(ceiling)
        anchors = {k: (lo[k], hi[k]) for k in T1_WEIGHTS}

        def evaluate_one(x):
            raw = scorer.raw(x)
            return raw, aggregate(raw, anchors)

        baseline = {s: evaluate_one(x) for s, x in static.items()}
        for (t, s), matrix in dynamic.items():
            r0, a = baseline[s]
            r1, b = evaluate_one(matrix)
            row = dict(batch=name, train=t, seed=s, static=a["score"], sde=b["score"],
                       gain=b["score"] - a["score"])
            for k, weight in T1_WEIGHTS.items():
                row[k + "_points"] = 100 * weight * (b["skill"][k] - a["skill"][k])
                row[k + "_static"] = r0[k]
                row[k + "_sde"] = r1[k]
            rows.append(row)
        print(f"Scored {name}", flush=True)
        del scorer
    with (out / "paired.tsv").open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    stats = {k: mean(float(r[k]) for r in rows) for k in rows[0] if k not in ("batch", "train", "seed")}
    stats.update(pairs=len(rows), wins=sum(bool(r["gain"] > 0) for r in rows))
    write_json(out / "scores.json", stats)
    return stats


def composition(reference, vocab, fractions, labels):
    """Report TV on shared coarse names plus one residual category."""
    names = sorted(set(vocab) & set(labels))
    start = np.asarray(vocab)[reference.snapshot.cell_type.numpy()]

    def counts(y):
        return np.array([np.mean(y == name) for name in names] + [np.mean(~np.isin(y, names))])

    common_columns = [list(vocab).index(name) for name in names]
    other_columns = ~np.isin(vocab, names)
    q = np.asarray([np.r_[v[common_columns], v[other_columns].sum()] for v in fractions.values()])
    p = counts(start)
    b = np.stack([counts(labels[np.load(rows, allow_pickle=False)]) for _, rows, _ in batch_rows()])
    k = names.index("SV-CM")
    return dict(shared_names=names, sv_start=float(p[k]), sv_truth=float(b[:, k].mean()),
                sv_pred=float(q[:, k].mean()),
                tv_copy=float(np.abs(b - p).sum(axis=1).mean() / 2),
                tv_model=float(np.abs(b[:, None, :] - q[None, :, :]).sum(axis=2).mean() / 2))


def analyze(out, model, reference, target, train=None):
    from report_graphics import export_distribution, export_sv
    static, dynamic, fractions, sample = predictions(reference, model.encoder)
    _verify(target, _manifest()["validation"]["target_sha256"])
    stats = composition(reference, model.dynamics.type_vocab, fractions, read_labels(target))
    if train is not None:
        stats["sv_train"] = list(train)
        export_sv(out, train, stats["sv_start"], stats["sv_truth"], stats["sv_pred"])
    write_json(out / "composition.json", stats)
    export_distribution(out, sample[0], projection(target, model.encoder), sample[1])
    print("Wrote spatial bins in PC coordinates and composition statistics", flush=True)
    scores = evaluate(out, target, reference.expression, list(model.encoder.output_genes), static, dynamic)
    print(json.dumps(scores, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Official E9.5_RNA.h5ad")
    parser.add_argument("--target", type=Path, required=True, help="Authorized E10.5_RNA.h5ad")
    parser.add_argument("--early", type=Path, help="E8.5_RNA.h5ad, for the historical SV-CM plot")
    parser.add_argument("--out", type=Path, required=True, help="A new directory outside the source tree")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if not args.target.is_file():
            parser.error("Supply the authorized E10.5 target to evaluate this retrospective comparison.")
        model = load_model()
        ref = load_reference(model, args.reference)
        train = None
        if args.early:
            _verify(args.early, E85_SHA)
            train = [training_fraction(args.early, "E8.5"), training_fraction(args.reference, "E9.5")]
        args.out.mkdir(parents=True, exist_ok=False)
        analyze(args.out, model, ref, args.target, train)


if __name__ == "__main__":
    main()

