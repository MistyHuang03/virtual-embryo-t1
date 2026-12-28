"""Prespecified v0.8.7 gates and paired, two-level T1 selection."""
from statistics import mean

from .stage5 import BATCHES
from .stage5_selection import BASELINES, BOUNDS, METRICS, advantage, choose, judge

B0 = 'Route2-B-growth'
CP = 'v0.8.6-B-growth-cp10k'
REFERENCE = 'Route3-zero'
FIELDS = (*METRICS, 'score')
PUBLISHED = {
    'pseudobulk_shift': dict(de_score=-.2320, de_direction=.1011, mmd_u=.08082, variogram=.008888, score=47.76),
    'copy_last': dict(de_direction=0., mmd_u=.08798, variogram=.005726, score=50.),
}
# choose() identifies route buckets from prefixes. This alias is local to the comparison.
CP_BUCKET = 'Route2-B-v0.8.6-growth-cp10k'


def means(records):
    rows = list(records)
    return {k: mean(r[k] for r in rows) for k in FIELDS}


def split(rows):
    batches = {b: {'mean': means(r for r in rows if r['batch'] == b)} for b in BATCHES}
    return dict(batches=batches, eval1=batches['eval1']['mean'],
                eval23=means(batches[b]['mean'] for b in BATCHES[1:]),
                overall=means(v['mean'] for v in batches.values()))


def gates(group, baselines):
    historical = judge(group, baselines)
    raw = group['overall']
    # Compare unrounded paired means and enforce the numerical cutoffs in the protocol.
    relative = {
        arm: {k: advantage(raw[k], cutoff, k) > 0 and
                 advantage(raw[k], baselines[arm]['overall'][k], k) > 0
              for k, cutoff in bounds.items()}
        for arm, bounds in PUBLISHED.items()
    }
    absolute = {k: advantage(raw[k], BOUNDS[k], k) >= 0 for k in METRICS if k != 'de_score'}
    return dict(main=all(all(v.values()) for v in relative.values()) and all(absolute.values()),
                relative=relative, non_des_absolute=absolute, historical=historical['composite'],
                strict=historical['strict'], strict_batches=historical['strict_batches'])


def selection(groups, decisions):
    if not decisions[B0]['main']:
        raise ValueError('Archived B0 failed prespecified gates. Verify the paired evaluation.')
    def outranks(a, b):
        x, y = groups[a]['overall'], groups[b]['overall']
        return (x['score'], -x['mmd_u']) > (y['score'], -y['mmd_u'])

    def generalizes(a, b):
        return groups[a]['eval23']['score'] > groups[b]['eval23']['score']

    benchmark = CP if decisions[CP]['main'] and generalizes(CP, B0) and outranks(CP, B0) else B0
    candidates = [a for a in groups if a.startswith(('Route2-B-iso-', 'Route2-A-v2-', 'Route3-v2-'))]
    eligible = [a for a in candidates if decisions[a]['main'] and generalizes(a, benchmark)]
    finalists = [benchmark, *eligible]
    buckets = {CP_BUCKET if a == CP else a: groups[a] for a in finalists}
    picked = choose(buckets, buckets)
    return dict(benchmark=benchmark, eval23_gain={a: groups[a]['eval23']['score']
                - groups[benchmark]['eval23']['score'] for a in candidates}, finalists=finalists,
                **{k: CP if v == CP_BUCKET else v for k, v in picked.items()})


def summarize(rows, jobs):
    by_id = {j['id']: j for j in jobs}
    expected = {(b, i) for b in BATCHES for i in by_id}
    if len(rows) != len(expected) or {(r['batch'], r['id']) for r in rows} != expected:
        raise ValueError('Incomplete or duplicate batch/forecast pairs')
    groups = {}
    for r in rows:
        if any(r[k] != by_id[r['id']][k] for k in ('arm', 'train_seed', 'seed')):
            raise ValueError('Unpaired forecast metadata')
    for arm in dict.fromkeys(j['arm'] for j in jobs):
        subset = [r for r in rows if r['arm'] == arm]
        item = groups[arm] = split(subset)
        item['by_training_seed'] = {
            str(t): split([r for r in subset if r['train_seed'] == t])
            for t in sorted({r['train_seed'] for r in subset if r['train_seed'] is not None})
        }
    baselines = {a: groups[a] for a in BASELINES}
    decisions = {a: gates(g, baselines) for a, g in groups.items() if a not in BASELINES}
    paired = []
    controls = {(r['batch'], r['train_seed'], r['seed']): r for r in rows if r['arm'] == B0}
    for r in rows:
        if r['arm'] == CP:
            old = controls[(r['batch'], r['train_seed'], r['seed'])]
            paired.append({**{k: r[k] for k in ('batch', 'train_seed', 'seed')},
                           **{k: r[k] - old[k] for k in FIELDS}})
    return dict(groups=groups, gates=decisions, selection=selection(groups, decisions),
                cp10k_differences=paired, cp10k_mean_difference=split(paired))
