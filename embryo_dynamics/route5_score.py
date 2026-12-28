"""Exactly one early evaluation of the sealed training choice. No alternative checkpoint argument."""
from .route5_protocol import (ARMS, CODE, ROOT, SHA, STAGE0, STAGES, digest, expected_input, isolate,
                              latent_path, record, registered, verify_lock)

if __name__ == '__main__':
    isolate('screen')

import numpy as np
import torch
from .diagnostics_early import centroid_displacements
from .route5_expression import expression_pair
from .route5_fit import predictions
from .route5_model import AffineBW
from .stage3 import LatentGate, inputs


def held_gate(protocol):
    for name in STAGES:
        expected_input(latent_path(name), protocol)
        expected_input(STAGE0/f'{name}_holdout_rows.npy', protocol)
    expected_input(CODE/'data/latents/manifest.json', protocol)
    _, held, split = inputs(CODE/'data')
    return LatentGate(held), split


def latent_receipt(gate, pred, arm, protocol):
    m = gate.measure(pred)
    by_type = centroid_displacements(gate.x, gate.y, pred)
    worst = min(m['cosines'], key=m['cosines'].get)
    minimum = m['cosines'][worst]
    checks = dict(variance=.85 <= m['variance_ratio'] <= 1.15, sw_below_copy=m['sw'] < m['copy_sw'],
                  sw=m['sw'] <= protocol['early']['sw_max'][arm], shared_classes=len(m['cosines']) == 11,
                  min_cosine=minimum >= protocol['early']['min_cosine'][arm], blood=m['cosines']['Blood'] >= .8)
    return dict(metrics=m, by_type=by_type, worst_type=worst, min_cosine=minimum, blood=m['cosines']['Blood'],
                checks=checks, passed=all(checks.values()))


def run():
    p = registered()
    lock = verify_lock()
    model = AffineBW.load(ROOT/'weights.npz')
    if list(model.config) != lock['config'] or model.model_id != lock['model_id']:
        raise ValueError('Wrong sealed model')
    # Exclusive creation before any holdout access also prevents a simultaneous second evaluation.
    lock_sha = digest(ROOT/'config-lock.json')
    record(ROOT/'screen-started.json', dict(registration=SHA, lock_sha256=lock_sha,
                                           weights_sha256=lock['artifacts']['weights.npz']))
    gate, split = held_gate(p)
    for name, snap in zip(STAGES, (gate.x, gate.y)):
        rows = np.load(STAGE0/f'{name}_holdout_rows.npy', allow_pickle=False)
        with np.load(latent_path(name), allow_pickle=False) as data:
            labels = np.asarray(snap.type_vocab)[snap.cell_type.numpy()]
            np.testing.assert_array_equal(labels, data['celltype_coarse'][rows])
            np.savez_compressed(ROOT/f'early-{name}-rows.npz', rows=rows, barcodes=data['barcodes'][rows],
                                types=labels, type_vocab=np.asarray(snap.type_vocab), split=data['split'][rows],
                                z=snap.z.numpy())
    source = gate.x
    labels = np.asarray(source.type_vocab)[source.cell_type.numpy()]
    pair = model.predict_latent(source.z.numpy(), labels, source_stage='E8.5', model_id=source.representation_id)
    np.savez_compressed(ROOT/'early-forecast.npz', **pair._asdict())
    forecasts = predictions(source, pair)
    latent = {arm: latent_receipt(gate, forecasts[arm], arm, p) for arm in ARMS}
    expression = expression_pair(gate, forecasts, p)
    failed = [f'{arm}.{kind}.{key}' for arm in ARMS for kind, group in (('latent', latent), ('expression', expression))
              for key, passed in group[arm]['checks'].items() if not passed]
    record(ROOT/'decision.json', dict(status='S5-Fail' if failed else 'S5-Pass', failed=failed,
           config=lock['config'], registration=SHA, config_lock_sha256=lock_sha,
           weights_sha256=digest(ROOT/'weights.npz'), split=split, latent=latent, expression=expression,
           early_artifacts={f.name: digest(f) for f in sorted(ROOT.glob('early-*.npz'))},
           future_stages_opened=[], formal_predictions=[], formal_evaluations=[]))
    print('S5-Fail' if failed else 'S5-Pass', failed, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run()
