"""Prespecified paired comparisons and two-level selection on three local T1 batches."""
import numpy as np

from .metrics.t1 import LOWER_IS_BETTER, T1_WEIGHTS

METRICS = tuple(T1_WEIGHTS)
BOUNDS = dict(de_score=-0.05, de_direction=0.11, mmd_u=0.080, variogram=0.0065)
BASELINES = ('copy_last', 'pseudobulk_shift')
ROUTE2_MARGIN = 0.5
CROSS_ROUTE_MARGIN = 1.0


def stats(records):
    a = np.array([[r[k] for k in (*METRICS, 'score')] for r in records], dtype=float)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite T1 score')
    return {name: dict(zip((*METRICS, 'score'), reducer(a, axis=0).tolist()))
            for name, reducer in [('mean', np.mean), ('min', np.min), ('max', np.max)]}


def advantage(value, ref, metric):
    return ref - value if metric in LOWER_IS_BETTER else value - ref


def judge(group, baselines):
    mean = group['overall']
    worse, absolute, strict_batches, pairwise = {}, {}, {}, {}
    for key in METRICS:
        worse[key] = max(advantage(mean[key], b['overall'][key], key) for b in baselines.values()) > 0
        absolute[key] = advantage(mean[key], BOUNDS[key], key) >= 0
    for batch, summary in group['batches'].items():
        pairwise[batch] = {
            label: {k: advantage(summary['mean'][k], b['batches'][batch]['mean'][k], k)
                    for k in (*METRICS, 'score')} for label, b in baselines.items()}
        strict_batches[batch] = all(d[k] >= 0 for d in pairwise[batch].values() for k in METRICS)
    higher = all(mean['score'] > b['overall']['score'] for b in baselines.values())
    return dict(composite=higher and all(worse.values()) and all(absolute.values()), strict=all(strict_batches.values()),
                higher_total=higher, better_than_worse=worse, absolute=absolute,
                strict_batches=strict_batches, paired_advantages=pairwise)


def choose(groups, eligible):
    def best(names):
        return min(names, key=lambda a: (-groups[a]['overall']['score'], groups[a]['overall']['mmd_u'], a),
                   default=None)
    def score(name):
        return groups[name]['overall']['score']
    a, b, three = (best([n for n in eligible if n.startswith(prefix)])
                   for prefix in ('Route2-A-', 'Route2-B-', 'Route3-'))
    two = best([n for n in (a, b) if n])
    if a and b and abs(score(a) - score(b)) < ROUTE2_MARGIN:
        two = b
    winner = best([n for n in (two, three) if n])
    if two and three and abs(score(two)-score(three)) < CROSS_ROUTE_MARGIN:
        winner = two
    return dict(route2=two, route3=three, selected=winner)


def summarize(rows, jobs):
    # Every arm has the same seed set on all three batches. Reject missing or duplicated pairs.
    keys = [(r['batch'], r['id']) for r in rows]
    expected = {(b,j['id']) for b in ('eval1','eval2','eval3') for j in jobs}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('Incomplete or duplicate batch/forecast pairs')
    groups = {}
    for arm in dict.fromkeys(j['arm'] for j in jobs):
        arm_rows = [r for r in rows if r['arm'] == arm]
        batches = {b: stats([r for r in arm_rows if r['batch'] == b]) for b in ('eval1','eval2','eval3')}
        item = groups[arm] = dict(batches=batches, overall=stats([v['mean'] for v in batches.values()])['mean'])
        if arm.startswith('Route2-B'):
            item['by_training_seed'] = {}
            for seed in sorted({r['train_seed'] for r in arm_rows}):
                subset = [r for r in arm_rows if r['train_seed'] == seed]
                bm = {b: stats([r for r in subset if r['batch'] == b])['mean'] for b in batches}
                item['by_training_seed'][str(seed)] = dict(batches=bm, overall=stats(list(bm.values()))['mean'])
    baselines = {k: groups[k] for k in BASELINES}
    gates = {k: judge(g, baselines) for k,g in groups.items() if k.startswith('Route')}
    decision = choose(groups, [k for k,v in gates.items() if v['composite']])
    return dict(groups=groups, gates=gates, selection=decision,
                attribution_required=not any(v['composite'] for v in gates.values()) or
                all(groups[k]['overall']['de_score'] < 0 for k in gates))
