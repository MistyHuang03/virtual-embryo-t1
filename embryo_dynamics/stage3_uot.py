"""Fit the type-stratified prototypes once and select one finite coupling on the early holdout."""

import argparse
from dataclasses import replace
from pathlib import Path
import time

import torch

from .predict import predict
from .real_t1 import CODE, write_json
from .stage3 import inputs, LatentGate, rank, save_arm
from .train import fit, FitConfig


def run(data, out):
    out.mkdir(parents=True, exist_ok=False)
    train, held, records = inputs(data)
    write_json(out / 'inputs.json', records)
    gate = LatentGate(held)
    cfg = FitConfig(
        drift='prototype_uot',
        latent_scale_mode='isotropic',
        kernel_scale_mode='radius',
        hidden_dim=64,
        batch_size=256,
    )
    start = time.monotonic()
    model = fit(train, cfg)
    fit_seconds = time.monotonic() - start
    grid = []
    for eps in (4.0, 6.0, 8.0):
        for tau in (2.0, 5.0, 15.0):
            model.motion.solve(eps, tau)
            for bandwidth in (0.25, 0.5, 1.0, 2.0):
                scores = {}
                for growth, name in ((False, 'zero'), (True, 'growth')):
                    model.motion.cfg = replace(
                        cfg, uot_epsilon=eps, uot_tau=tau, uot_bandwidth=bandwidth, uot_growth=growth
                    )
                    model = replace(model, config=model.motion.cfg)
                    pred = predict(model, held[0], [1], seed=17, mode='e85_to_e95_eval')[1]
                    scores[name] = gate.measure(pred)
                grid.append(dict(epsilon=eps, tau=tau, bandwidth_multiple=bandwidth, arms=scores))
    best = min(grid, key=lambda row: max(rank(s) for s in row['arms'].values()))
    model.motion.solve(best['epsilon'], best['tau'])
    write_json(
        out / 'selection.json',
        dict(
            grid=grid,
            selected=best,
            fit_seconds=fit_seconds,
            prototypes=[len(model.motion.mass0), len(model.motion.mass1)],
            gamma=model.motion.gamma,
            median_nn=float(model.motion.median_nn),
            l95=float(model.motion.limit),
        ),
    )
    for growth, name in ((False, 'zero'), (True, 'growth')):
        cfg = replace(
            cfg,
            uot_epsilon=best['epsilon'],
            uot_tau=best['tau'],
            uot_bandwidth=best['bandwidth_multiple'],
            uot_growth=growth,
        )
        model = replace(model, config=cfg)
        model.motion.cfg = cfg
        measured = save_arm(out / name, model, gate, 'e85_to_e95_eval', {'selected': False})
        assert measured['selected'] == best['arms'][name]
    print(
        '3A',
        [(k, v['variance_ratio'], min(v['cosines'].values()), v['sw']) for k, v in best['arms'].items()],
        fit_seconds,
        flush=True,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=CODE / 'data')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.output)
