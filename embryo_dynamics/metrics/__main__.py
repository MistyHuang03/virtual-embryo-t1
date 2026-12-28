"""Score an E10.5 expression prediction locally with the T1:val panel."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .t1 import T1Scorer, T1_VAL_ANCHORS, UPSTREAM_REVISION


PANEL_SHA256 = '2aeae4cd284933956242bbc9c5ab4f565c1d2acc7cc3fd3037977e4bce8be4bf'


def align_genes(expression, names, panel):
    lookup = {name: i for i, name in enumerate(names)}
    if len(lookup) != len(names) or expression.shape[1] != len(names):
        raise ValueError('基因名须唯一且与矩阵列对齐')
    missing = [gene for gene in panel if gene not in lookup]
    if missing:
        raise ValueError(f'缺少 {len(missing)} 个验证面板基因，如 {missing[:5]}')
    if list(names) == list(panel):
        return expression
    return expression[:, [lookup[gene] for gene in panel]]


def read_expression(path, panel, row_file=None, *, submitted=False, expected_rows=None):
    from anndata import read_h5ad
    from scipy import sparse

    data = read_h5ad(path, backed='r')
    try:
        rows = slice(None)
        inverse = None
        row_count = data.n_obs
        if row_file is not None:
            requested = np.load(row_file, allow_pickle=False)
            if (requested.ndim != 1 or requested.dtype.kind not in 'iu' or len(requested) < 2
                    or requested.min() < 0 or requested.max() >= data.n_obs
                    or np.unique(requested).size != len(requested)):
                raise ValueError(f'{row_file} 须保存唯一、有效的零基行索引')
            order = np.argsort(requested)
            rows, inverse = requested[order], np.argsort(order)
            row_count = len(rows)
        if expected_rows is not None and row_count != expected_rows:
            raise ValueError(f'{path} 须传入官方工作集的 {expected_rows} 行，或提供对应行号')
        if submitted and not 1000 <= data.n_obs <= 5118:
            raise ValueError('T1:val 预测须包含 1000–5118 行')
        names = list(data.var_names)
        if submitted and names != panel:
            raise ValueError('预测 var_names 须与 T1:val 基因清单顺序完全一致')
        expression = data.X[rows, :]
        if inverse is not None:
            expression = expression[inverse]
        expression = align_genes(expression, names, panel).astype(np.float32, copy=False)
        values = expression.data if sparse.issparse(expression) else expression
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f'{path} 须提供有限、非负的 log-normalized .X')
        return expression
    finally:
        data.file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prediction', type=Path, required=True, help='解码后的 E10.5 .h5ad')
    parser.add_argument('--target', type=Path, required=True, help='实测 E10.5 .h5ad')
    parser.add_argument('--reference', type=Path, required=True, help='实测 E9.5 .h5ad')
    parser.add_argument('--genes', type=Path, required=True, help='官方 T1__val.genes.txt')
    parser.add_argument('--target-rows', type=Path, help='实测 E10.5 工作集行号 .npy')
    parser.add_argument('--reference-rows', type=Path, help='实测 E9.5 工作集行号 .npy')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    panel_bytes = args.genes.read_bytes()
    if sha256(panel_bytes).hexdigest() != PANEL_SHA256:
        parser.error('基因清单 SHA-256 与固定的 T1:val 面板文件不符')
    panel = panel_bytes.decode().splitlines()

    prediction = read_expression(args.prediction, panel, submitted=True)
    target = read_expression(args.target, panel, args.target_rows, expected_rows=1249)
    reference = read_expression(args.reference, panel, args.reference_rows, expected_rows=1706)
    score = T1Scorer(target, reference, seed=args.seed).score_validation(prediction)
    result = dict(protocol='local-t1-val', upstream_revision=UPSTREAM_REVISION, seed=args.seed,
                  panel_sha256=PANEL_SHA256, target_time=2, reference_time=1,
                  prediction_cells=prediction.shape[0], truth_cells=target.shape[0],
                  reference_cells=reference.shape[0], anchors=T1_VAL_ANCHORS,
                  inputs={k: str(v.resolve()) for k, v in vars(args).items()
                          if k != 'output' and isinstance(v, Path)}, **score)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    main()
