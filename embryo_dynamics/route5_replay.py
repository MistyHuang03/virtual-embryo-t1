"""Fresh-process verification of the single decision, without fitting, ranking, or selecting."""
from .route5_protocol import ARMS, ROOT, STAGE0, STAGES, digest, isolate, latent_path, read, record, registered, verify_lock

if __name__ == '__main__':
    isolate('replay')

import numpy as np
import torch
from .route5_expression import expression_pair
from .route5_fit import predictions
from .route5_model import AffineBW
from .route5_score import held_gate


def quantile_sw(x, w, y, directions):
    cy = np.arange(1, len(y) + 1, dtype=float) / len(y)
    terms = []
    for px, py in zip(directions @ x.T, directions @ y.T):
        order = np.argsort(px)
        px, py = px[order], np.sort(py)
        cx = np.minimum(1., np.cumsum(w[order]))
        cx[-1] = 1.
        levels = np.unique(np.r_[0., cx, cy])
        mid = (levels[1:] + levels[:-1]) / 2
        dif = px[np.searchsorted(cx, mid)] - py[np.searchsorted(cy, mid)]
        terms.append(np.diff(levels) @ (dif**2))
    return float(np.sqrt(np.mean(terms)))


def independent_latent(model_path, x, tx, y, ty, saved, pair):
    # Second implementation, using undamped A and per-row matrix products instead of stored B.
    with np.load(model_path, allow_pickle=False) as m:
        idx = np.searchsorted(m['names'], tx)
        np.testing.assert_array_equal(m['names'][idx], tx)
        center, shift = m['center'][idx], m['delta'][idx]
        v = x - center
        gamma = m['config'][2]
        z = x + shift + gamma * (np.einsum('nij,nj->ni', m['operator'][idx], v) - v)
        rates = m['growth'][idx]
    w0 = np.full(len(x), 1 / len(x))
    directions = torch.randn(128, x.shape[1], dtype=torch.float64, generator=torch.Generator().manual_seed(0)).numpy()
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    copy = quantile_sw(x, w0, y, directions)
    var_y = y.var(axis=0).sum()
    checks = {}
    for arm, w in zip(ARMS, (w0, rates / rates.sum())):
        m = saved[arm]['metrics']
        cosines = {}
        for name in np.intersect1d(tx, ty):
            sx, sy = tx == name, ty == name
            if min(sx.sum(), sy.sum()) < 20:
                continue
            origin = x[sx].mean(axis=0)
            observed = y[sy].mean(axis=0) - origin
            predicted = np.average(z[sx], axis=0, weights=w[sx]) - origin
            cosines[name] = (observed @ predicted) / (np.linalg.norm(observed) * np.linalg.norm(predicted))
        if set(m['cosines']) != set(cosines) or len(cosines) != 11:
            raise ValueError('Different shared classes')
        ratio = (w @ np.square(z - w @ z).sum(axis=1)) / var_y
        errors = dict(endpoint=float(np.max(abs(z - pair.z))), weight=float(np.max(abs(w - getattr(pair, arm)))),
                      variance_ratio=abs(ratio - m['variance_ratio']), sw=abs(quantile_sw(z, w, y, directions) - m['sw']),
                      copy_sw=abs(copy - m['copy_sw']), max_cosine=max(abs(v - m['cosines'][k]) for k, v in cosines.items()))
        if max(errors.values()) > 1e-10:
            raise ValueError(f'Independent latent calculation differs: {errors}')
        checks[arm] = errors
    return checks


def run():
    p = registered()
    lock = verify_lock()
    saved = read(ROOT/'decision.json')
    if (saved['config_lock_sha256'] != digest(ROOT/'config-lock.json') or saved['config'] != lock['config']
            or saved['weights_sha256'] != lock['artifacts']['weights.npz']):
        raise ValueError('Decision and locked model differ')
    for name, sha in saved['early_artifacts'].items():
        if digest(ROOT/name) != sha:
            raise ValueError(f'Early evidence changed: {name}')
    gate, split = held_gate(p)
    assert split == saved['split']
    labels = []
    for name, snap in zip(STAGES, (gate.x, gate.y)):
        rows = np.load(STAGE0/f'{name}_holdout_rows.npy')
        with np.load(latent_path(name), allow_pickle=False) as a, np.load(ROOT/f'early-{name}-rows.npz') as b:
            np.testing.assert_array_equal(rows, b['rows'])
            for k, dest in [('barcodes', 'barcodes'), ('celltype_coarse', 'types'), ('split', 'split'), ('Z', 'z')]:
                np.testing.assert_array_equal(a[k][rows], b[dest])
            np.testing.assert_array_equal(snap.z.numpy(), b['z'])
            labels.append(b['types'])
    weights = ROOT/'weights.npz'
    pair = AffineBW.load(weights).predict_latent(gate.x.z.numpy(), labels[0], source_stage='E8.5',
                                                model_id=gate.x.representation_id)
    with np.load(ROOT/'early-forecast.npz', allow_pickle=False) as original:
        for key, array in pair._asdict().items():
            np.testing.assert_array_equal(array, original[key])
    errors = independent_latent(weights, gate.x.z.numpy(), labels[0], gate.y.z.numpy(), labels[1], saved['latent'], pair)
    expr = expression_pair(gate, predictions(gate.x, pair), p, replay=True)
    if expr != saved['expression']:
        raise ValueError('Expression scores or controls differ')
    record(ROOT/'independent-replay.json', dict(decision_sha256=digest(ROOT/'decision.json'),
           weights_sha256=digest(weights), config=lock['config'], status=saved['status'],
           exact=['stage0 row order and cell identities', 'endpoints', 'zero and growth row weights',
                  'resampled source indices and original rows', 'all CSR expression entries',
                  'expression scores, six gates, CSS/copy controls and CP10K checks'],
           independent_latent_absolute_errors=errors, alternative='Undamped A, per-row NumPy product; '
           'weighted population moments, independent class cosines and integrated empirical quantile SW.',
           extra_models_fitted=0, future_stages_opened=[]))
    print('Exact replay of locked predictions and expression. Independent latent errors:', errors, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run()
