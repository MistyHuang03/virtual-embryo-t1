"""Training-only cross fitting and unique full-data refit. Run with python -B -m embryo_dynamics.route5_fit."""
from importlib.metadata import version
import os
import sys
from .route5_protocol import (ARMS, ROOT, SHA, STAGES, THREADS, digest, expected_input, isolate,
                              latent_path, record, registered, sources)

if __name__ == '__main__':
    isolate('fit')

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from .contracts import Prediction, Snapshot
from .evaluate import weighted_moments
from .route5_model import fit
from .stage3 import LatentGate


def folds_for(labels):
    strata = np.concatenate([np.char.add(str(i) + '/', a) for i, a in enumerate(labels)])
    fold_id = np.empty(len(strata), dtype=np.int64)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=17)
    for fold, (_, valid) in enumerate(splitter.split(np.zeros(len(strata)), strata)):
        fold_id[valid] = fold
    return np.split(fold_id, [len(labels[0])])


def candidate_summary(records):
    summary = {}
    for arm in ARMS:
        cols = {key: np.array([row[arm][key] for row in records]) for key in ('variance_ratio', 'sw')}
        summary[arm] = {key: {'mean': float(v.mean()), 'fold_sample_variance': float(v.var(ddof=1))}
                        for key, v in cols.items()}
    ratios = [summary[a]['variance_ratio']['mean'] for a in ARMS]
    return dict(by_arm=summary, eligible=all(.88 <= v <= 1.12 for v in ratios),
                worst_variance_distance=max(abs(v - 1) for v in ratios),
                mean_sw=sum(summary[a]['sw']['mean'] for a in ARMS) / 2)


def choose(summaries):
    eligible = [i for i, s in enumerate(summaries) if s['eligible']]
    if eligible:
        return min(eligible, key=lambda i: (summaries[i]['mean_sw'], i))
    return min(range(len(summaries)), key=lambda i: (summaries[i]['worst_variance_distance'],
                                                      summaries[i]['mean_sw'], i))


def load_train(stage, protocol):
    path = latent_path(stage)
    expected_input(path, protocol)
    with np.load(path, allow_pickle=False) as a:
        rows = np.flatnonzero(a['split'] == 'train')
        if a['model_id'].item() != protocol['coordinate_system']['model_id']:
            raise ValueError('Wrong latent model')
        np.testing.assert_array_equal(a['source_row'][rows], rows)
        return dict(rows=rows, z=a['Z'][rows], types=a['celltype_coarse'][rows], barcodes=a['barcodes'][rows])


def snapshot(z, labels, stage_index, model_id, vocab):
    return Snapshot(torch.from_numpy(z).double(), torch.from_numpy(np.searchsorted(vocab, labels)),
                    stage_index, model_id, tuple(vocab))


def predictions(source, forecast):
    z = torch.from_numpy(forecast.z)
    q = torch.nn.functional.one_hot(source.cell_type, len(source.type_vocab)).to(z)
    return {arm: Prediction(z, torch.from_numpy(getattr(forecast, arm)), q, source.time + 1,
                            source.representation_id, source.type_vocab) for arm in ARMS}


def cross_fit(train, folds, configs, model_id, folder):
    records = [[] for _ in configs]
    for fold in range(5):
        fit_args = [a[key][f != fold] for a, f in zip(train, folds) for key in ('z', 'types')]
        (zx, tx), (zy, ty) = [(a['z'][f == fold], a['types'][f == fold]) for a, f in zip(train, folds)]
        vocab = np.union1d(tx, ty)
        source = snapshot(zx, tx, 0, model_id, vocab)
        gate = LatentGate((source, snapshot(zy, ty, 1, model_id, vocab)))
        for i, config in enumerate(configs):
            model = fit(*fit_args, config, model_id)
            pred = model.predict_latent(zx, tx, source_stage='E8.5', model_id=model_id)
            model.save(folder/f'grid-{i}-fold-{fold}-weights.npz')
            np.savez_compressed(folder/f'grid-{i}-fold-{fold}-oof.npz', **pred._asdict())
            row = dict(fold=fold, n_source=len(zx), n_target=len(zy), copy_sw=gate.copy_sw)
            for arm, forecast in predictions(source, pred).items():
                row[arm] = dict(variance_ratio=float(weighted_moments(forecast)[1].trace()) / gate.var,
                                sw=gate.sw(forecast.z, forecast.weight))
            records[i].append(row)
    return [dict(config=cfg, folds=r, **candidate_summary(r)) for cfg, r in zip(configs, records)]


def run():
    p = registered()
    model_id = p['coordinate_system']['model_id']
    configs = p['configs_kappa_lambda_gamma']
    folder = ROOT/'train'
    folder.mkdir(exist_ok=False)
    train = [load_train(s, p) for s in STAGES]
    folds = folds_for([a['types'] for a in train])
    for stage, a, f in zip(STAGES, train, folds):
        np.savez_compressed(folder/f'{stage}-train.npz', **a, fold=f)
    candidates = cross_fit(train, folds, configs, model_id, folder)
    index = choose(candidates)
    record(folder/'cv.json', dict(candidates=candidates, selected_index=index, protocol=SHA))
    args = [a[key] for a in train for key in ('z', 'types')]
    model = fit(*args, configs[index], model_id)
    model.save(ROOT/'weights.npz')
    paths = [ROOT/'weights.npz', *sorted(folder.iterdir())]
    record(ROOT/'config-lock.json', dict(registration=SHA, model_id=model_id, config=configs[index],
           selected_index=index, fit_random_seeds=[], fold_seed=17, sources=sources(),
           training_input_sha256={s: digest(latent_path(s)) for s in STAGES},
           artifacts={str(path.relative_to(ROOT)): digest(path) for path in paths},
           python=sys.version, executable=sys.executable,
           packages={k: version(k) for k in ('torch', 'numpy', 'scipy', 'scikit-learn', 'h5py', 'anndata')},
           threads={k: os.environ[k] for k in THREADS},
           torch_intra_inter=[torch.get_num_threads(), torch.get_num_interop_threads()]))
    print('Locked', configs[index], digest(ROOT/'config-lock.json'), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run()
