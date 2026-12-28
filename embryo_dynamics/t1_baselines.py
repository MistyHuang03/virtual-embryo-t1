"""Published Virtual Embryo T1 reference rows for real E10.5 expression forecasts."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from . import __version__
from .metrics.__main__ import PANEL_SHA256, read_expression
from .metrics.t1 import T1Scorer, UPSTREAM_REVISION


GENES = Path(__file__).resolve().parents[1] / 'encoder_decoder_v1/model/output_genes.txt'
PREDICTORS = ('copy_last', 'pseudobulk_shift')
CONTROLS = ('ctrl_scale_ref', 'ctrl_shrink_ref', 'ctrl_one_cell')
REFERENCE_SITE = 'https://virtualembryo.ai/challenge/baselines'
NOTEBOOK = 'https://colab.research.google.com/drive/11kHZjd4IawoC6uwCqiHNuDGAYpoPlUQO'
NOTEBOOK_SHA256 = '26230561ea2f9f71148bce11c5a4fb6bc8b580188b5a4fcd77ef1bc2724879b6'


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def pseudobulk_shift(previous, previous_types, last, last_types):
    """Apply the default Colab recipe to non-negative expression on one ordered gene panel."""
    previous_types, last_types = np.asarray(previous_types), np.asarray(last_types)
    if (previous.ndim != 2 or last.ndim != 2 or previous.shape[1] != last.shape[1]
            or previous_types.shape != (previous.shape[0],) or last_types.shape != (last.shape[0],)):
        raise ValueError('Expression columns and cell-type labels must align.')
    if pd.isna(previous_types).any() or pd.isna(last_types).any():
        raise ValueError('Missing cell-type annotations.')
    pred = np.array(_dense(last), dtype=np.float32, order='C', copy=True)
    for label in np.intersect1d(previous_types, last_types):
        matching = last_types == label
        last_group = pred[matching]
        previous_group = np.ascontiguousarray(_dense(previous[previous_types == label]), dtype=np.float32)
        change = last_group.mean(axis=0) - previous_group.mean(axis=0)
        pred[matching] = np.maximum(last_group + change, 0)
    return pred


def target_halves(rows, seed=0):
    """Apply the upstream split_half permutation to an ordered working pool of target rows."""
    rows = np.asarray(rows)
    if (rows.ndim != 1 or rows.dtype.kind not in 'iu' or len(rows) < 4
            or len(np.unique(rows)) != len(rows) or np.any(rows < 0)):
        raise ValueError('Expected unique non-negative indices of at least four target cells.')
    order = np.random.default_rng(seed).permutation(len(rows))
    middle = len(rows) // 2
    return rows[order[:middle]], rows[order[middle:]]


@contextmanager
def _new_run(output):
    """Publish a complete run in a new directory without replacing earlier results."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.t1-baselines-') as tmp:
        work = Path(tmp) / 'run'
        work.mkdir()
        yield work
        if output.exists():
            raise FileExistsError(output)
        work.rename(output)


def _panel(path):
    genes = Path(path).read_text(encoding='utf-8-sig').splitlines()
    if sha256(('\n'.join(genes) + '\n').encode()).hexdigest() != PANEL_SHA256:
        raise ValueError('Expected the ordered T1:val gene panel.')
    return genes


def _observations(path, row_file):
    dataset = ad.read_h5ad(path, backed='r')
    try:
        rows = np.arange(dataset.n_obs) if row_file is None else np.load(row_file, allow_pickle=False)
        obs = dataset.obs.iloc[rows]
        if obs['celltype'].isna().any() or not obs.index.is_unique:
            raise ValueError(f'{path}: expected celltype and unique barcodes.')
        return rows, obs['celltype'].to_numpy(dtype=str), obs.index.to_numpy(dtype=str)
    finally:
        dataset.file.close()


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def build_predictions(previous_path, last_path, output, *, previous_rows=None, last_rows=None, genes=GENES):
    """Write all five history-only rows. This interface takes no target-stage input."""
    panel = _panel(genes)
    with _new_run(output) as work:
        previous = read_expression(previous_path, panel, previous_rows)
        last = read_expression(last_path, panel, last_rows)
        before, previous_types, _ = _observations(previous_path, previous_rows)
        rows, last_types, barcodes = _observations(last_path, last_rows)
        obs = pd.DataFrame({'E9.5_source_barcode': barcodes, 'source_row': rows,
                            'celltype': last_types}, index=barcodes)
        var = pd.DataFrame(index=panel)

        def write(name, matrix):
            ad.AnnData(matrix, obs=obs.copy(), var=var.copy()).write_h5ad(work / f'{name}.h5ad',
                                                                         compression='lzf')

        write('copy_last', last)
        write('pseudobulk_shift', pseudobulk_shift(previous, previous_types, last, last_types))
        write('ctrl_scale_ref', last * np.float32(2))
        write('ctrl_shrink_ref', last * np.float32(0.99))
        # Use the same float32 row reduction as the dense official control.
        center = _dense(last).mean(axis=0)
        write('ctrl_one_cell', np.tile(center, (len(rows), 1)))
        np.save(work / 'previous_rows.npy', before)
        np.save(work / 'reference_rows.npy', rows)
        (work / 'T1__val.genes.txt').write_text('\n'.join(panel) + '\n')
        unsupported = ~np.isin(last_types, np.unique(previous_types))
        _write_json(work / 'manifest.json', dict(
            version=__version__, scope='T1:val; local supplied cells', official=REFERENCE_SITE,
            notebook=NOTEBOOK, notebook_sha256=NOTEBOOK_SHA256, label='obs.celltype', damp=1.0,
            previous=str(Path(previous_path).resolve()), last=str(Path(last_path).resolve()),
            previous_count=len(before), last_count=len(rows), gene_count=len(panel),
            unchanged_types=np.unique(last_types[unsupported]).tolist(), unchanged_no_previous=int(unsupported.sum()),
            predictors=PREDICTORS, controls=CONTROLS))


def evaluate(predictions, target_path, truth_rows, ceiling_rows, output, *, comparisons=(), score_seed=0):
    """Score common truth and reference, with a separate disjoint target half as the ceiling."""
    predictions = Path(predictions)
    truth_rows, ceiling_rows = np.asarray(truth_rows), np.asarray(ceiling_rows)
    if np.intersect1d(truth_rows, ceiling_rows).size or abs(len(truth_rows) - len(ceiling_rows)) > 1:
        raise ValueError('Truth and ceiling must be two disjoint, equally split target halves.')
    panel = _panel(predictions / 'T1__val.genes.txt')
    paths = {name: predictions / f'{name}.h5ad' for name in (*PREDICTORS, *CONTROLS)}
    for extra in map(Path, comparisons):
        if extra.stem in paths or extra.stem == 'ceiling':
            raise ValueError(f'Duplicate reference/comparison name: {extra.stem}')
        paths[extra.stem] = extra
    with _new_run(output) as work:
        truth_file, ceiling_file = work / 'truth_rows.npy', work / 'ceiling_rows.npy'
        np.save(truth_file, truth_rows, allow_pickle=False)
        np.save(ceiling_file, ceiling_rows, allow_pickle=False)
        target = read_expression(target_path, panel, truth_file)
        ceiling = read_expression(target_path, panel, ceiling_file)
        ref = read_expression(paths['copy_last'], panel, submitted=True)
        scorer = T1Scorer(target, ref, seed=score_seed)
        scores = {name: scorer.raw(read_expression(path, panel, submitted=True)) for name, path in paths.items()}
        scores['ceiling'] = scorer.raw(ceiling)
        target_data = ad.read_h5ad(target_path, backed='r')
        try:
            bars = target_data.obs_names[ceiling_rows].to_numpy(dtype=str)
        finally:
            target_data.file.close()
        obs = pd.DataFrame({'target_source_row': ceiling_rows}, index=bars)
        ad.AnnData(ceiling, obs=obs, var=pd.DataFrame(index=panel)).write_h5ad(work / 'ceiling.h5ad',
                                                                              compression='lzf')
        _write_json(work / 'metrics.json', dict(
            protocol='local T1:val raw; exact official working rows unverified', score_seed=score_seed,
            scorer_revision=UPSTREAM_REVISION, target=str(Path(target_path).resolve()), truth_count=len(truth_rows),
            ceiling_count=len(ceiling_rows), target_overlap=0,
            input_files={name: str(path.resolve()) for name, path in paths.items()},
            n_true_up=len(scorer.up), n_true_down=len(scorer.down), raw=scores))
    return scores


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    predict = sub.add_parser('predict', help='Build history-only reference predictions')
    predict.add_argument('--previous', type=Path, required=True)
    predict.add_argument('--last', type=Path, required=True)
    predict.add_argument('--previous-rows', type=Path)
    predict.add_argument('--last-rows', type=Path, help='Ordered E9.5 working rows; omit for an already cut input')
    predict.add_argument('--genes', type=Path, default=GENES)
    predict.add_argument('--output', type=Path, required=True)
    score = sub.add_parser('score', help='Add the split-half ceiling and score all rows')
    score.add_argument('--predictions', type=Path, required=True)
    score.add_argument('--target', type=Path, required=True)
    choice = score.add_mutually_exclusive_group(required=True)
    choice.add_argument('--target-pool', type=Path, help='Ordered target working rows to split')
    choice.add_argument('--truth-rows', type=Path, help='Supply with --ceiling-rows to reuse an existing split')
    score.add_argument('--ceiling-rows', type=Path)
    score.add_argument('--split-seed', type=int, default=0)
    score.add_argument('--score-seed', type=int, default=0)
    score.add_argument('--compare', type=Path, action='append', default=[])
    score.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'predict':
        build_predictions(args.previous, args.last, args.output, previous_rows=args.previous_rows,
                          last_rows=args.last_rows, genes=args.genes)
        return
    if bool(args.truth_rows) != bool(args.ceiling_rows):
        parser.error('Supply --truth-rows and --ceiling-rows together, or use --target-pool alone.')
    if args.target_pool:
        truth, ceiling = target_halves(np.load(args.target_pool, allow_pickle=False), args.split_seed)
    else:
        truth, ceiling = (np.load(p, allow_pickle=False) for p in (args.truth_rows, args.ceiling_rows))
    evaluate(args.predictions, args.target, truth, ceiling, args.output,
             comparisons=args.compare, score_seed=args.score_seed)


if __name__ == '__main__':
    main()
