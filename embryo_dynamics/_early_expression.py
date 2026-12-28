"""Blockwise expression audit on the two early stages, in decoder gene order."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import mannwhitneyu

from .metrics.t1 import T1Scorer, _significant_effects


def _de_coverage(pvalues, delta, panel):
    up, down = _significant_effects(pvalues, delta)
    result = {}
    for name, genes in [('up', up), ('down', down), ('combined', np.r_[up, down])]:
        inside = int(panel[genes].sum())
        result[name] = dict(total=len(genes), inside=inside, outside=len(genes) - inside,
                            fraction_inside=inside / len(genes) if len(genes) else None,
                            fraction_outside=1 - inside / len(genes) if len(genes) else None)
    return result


def _shift_block(x85, x95, train, types, shared):
    """Fit class shifts on train, apply to held-out E8.5, audit clipping on observed E9.5."""
    held = x85[~train[0]].copy()
    held_types = types[0][~train[0]]
    # Per sign: sums of magnitudes before / after clipping, over cells and genes.
    clipping = np.zeros((2, 2))
    for label in shared:
        source = types[0] == label
        target = types[1] == label
        delta = (x95[target & train[1]].mean(axis=0, dtype=np.float64)
                 - x85[source & train[0]].mean(axis=0, dtype=np.float64))
        rows = held_types == label
        held[rows] = np.maximum(0, held[rows] + delta)

        observed = x95[target]
        actual = (np.maximum(0, observed + delta) - observed).sum(axis=0)
        for i, mask in enumerate((delta > 0, delta < 0)):
            clipping[i, 0] += len(observed) * np.abs(delta[mask]).sum()
            clipping[i, 1] += np.abs(actual[mask]).sum()
    return held, clipping


def _collect(stage_data, stages, encoder, reference, truth, shifted):
    train = [s.split == 'train' for s in stages]
    types = [s.types for s in stages]
    shared = np.intersect1d(types[0][train[0]], types[1][train[1]])
    width = encoder.n_output_genes
    panel = np.isin(encoder.output_genes, encoder.input_genes)
    detected = [np.zeros(len(s.z), dtype=int) for s in stages]
    total = [np.zeros(len(s.z)) for s in stages]
    normalized_counts = [np.zeros(len(s.z)) for s in stages]
    delta, pvalues = np.empty(width), np.empty(width)
    clipping = np.zeros((2, 2))
    matrices = [a.X for a in stage_data]  # Verified early CSC releases, aligned by gene ID.
    for start in range(0, width, 64):
        cols = slice(start, min(start + 64, width))
        pair = [m[:, cols].toarray() for m in matrices]
        for j, x in enumerate(pair):
            if not np.isfinite(x).all() or x.min() < 0:
                raise ValueError('Expected finite nonnegative log expression')
            detected[j] += np.count_nonzero(x, axis=1)
            total[j] += x.sum(axis=1, dtype=np.float64)
            normalized_counts[j] += np.expm1(x, dtype=np.float64).sum(axis=1)
        a, b = [x[mask] for x, mask in zip(pair, train)]
        delta[cols] = b.mean(axis=0, dtype=np.float64) - a.mean(axis=0, dtype=np.float64)
        pvalues[cols] = mannwhitneyu(b, a, axis=0, alternative='two-sided').pvalue
        reference[:, cols], truth[:, cols] = pair[0][~train[0]], pair[1][~train[1]]
        shifted[:, cols], sums = _shift_block(*pair, train, types, shared)
        clipping += sums
    qc = {}
    for j, name in enumerate(('E8.5', 'E9.5')):
        qc[name] = dict(n_cells=len(total[j]), median_detected_genes=float(np.median(detected[j])),
                        nonzero_fraction=float(detected[j].mean() / width),
                        median_total_log_expression=float(np.median(total[j])),
                        median_total_normalized_counts=float(np.median(normalized_counts[j])))
    matched = np.isin(types[1], shared)
    clip = {}
    for direction, (intended, actual) in zip(('up', 'down'), clipping):
        denom = len(types[1]) * width
        clip[direction] = dict(intended_mean_magnitude=intended / denom, actual_mean_magnitude=actual / denom,
                               penetration=actual / intended if intended else None)
    return dict(all_cell_qc=qc, train_de=dict(
        method='two-sided Mann-Whitney, BH q<=0.05 across all genes, abs(mean difference)>=0.25',
        panel_genes=int(panel.sum()), total_genes=width, **_de_coverage(pvalues, delta, panel)),
        clipping_on_observed_E95=dict(
            aggregation='sign of class/gene train delta; sum magnitudes across cells and genes; unmatched shift=0',
            n_cells=len(matched), n_matched=int(matched.sum()), **clip),
        within_period_shift=dict(shared_train_types=shared.tolist(), unmatched_source_holdout_cells=int(
            (~np.isin(types[0][~train[0]], shared)).sum())))


def expression_audit(stage_data, stages, encoder, predicted_z, work):
    """Use disk-backed equal-cell scoring matrices; dense training data only in 64-gene blocks."""
    with TemporaryDirectory(dir=work) as scratch:
        def array(name, rows):
            return np.memmap(Path(scratch) / name, mode='w+', dtype=np.float32,
                             shape=(rows, encoder.n_output_genes))
        n85, n95 = [np.count_nonzero(s.split != 'train') for s in stages]
        reference, truth, shifted = array('reference', n85), array('truth', n95), array('shifted', n85)
        audit = _collect(stage_data, stages, encoder, reference, truth, shifted)
        print('Scoring three expression arms on all held-out cells.', flush=True)
        scorer = T1Scorer(truth, reference, seed=0)
        scores = dict(copy_last=scorer.raw(reference), within_period_shift=scorer.raw(shifted))
        # Reuse the scratch prediction buffer after scoring the shift.
        for start in range(0, n85, 64):
            rows = slice(start, min(start + 64, n85))
            shifted[rows] = encoder.decode(predicted_z[rows], batch_size=64)
        scores['dynamics_decode'] = scorer.raw(shifted)
        return audit, dict(raw=scores, score_seed=0, n_true_up=len(scorer.up), n_true_down=len(scorer.down))
