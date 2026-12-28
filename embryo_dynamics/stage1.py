"""Fit one phase-1 candidate and evaluate on the exact stage-0 holdout."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from . import __version__
from .contracts import ParticleState
from .data import StratifiedSampler
from .diagnostics_early import NAMES, latent_audit
from .losses import joint_mmd_squared
from .predict import predict
from .real_t1 import CODE, Stage, checksum, write_json
from .train import FitConfig, fit, load_checkpoint, save_checkpoint


STAGE0 = CODE / 'runs/v0.8.1-stage0-diag-r3'


def early_splits(folder, baseline):
    manifest = json.loads((baseline / 'manifest.json').read_text())
    stages, records = [], {}
    for i, name in enumerate(NAMES):
        path = folder / f'{name}_latents.npz'
        digest = checksum(path)
        if digest != manifest['inputs'][name]['latents_sha256']:
            raise ValueError(f'{name} differs from the stage-0 latent archive')
        rows_file = baseline / f'{name}_holdout_rows.npy'
        with np.load(path, allow_pickle=False) as a:
            if a['model_id'].item() != manifest['decoder_id']:
                raise ValueError('Wrong latent representation')
            split = a['split']
            np.testing.assert_array_equal(np.flatnonzero(split != 'train'), np.load(rows_file, allow_pickle=False))
            stages.append(Stage(a['Z'], a['celltype_coarse'], split, a['barcodes'], i, a['model_id'].item()))
        records[name] = dict(latents_sha256=digest, holdout_sha256=checksum(rows_file),
                             n_train=int(sum(split == 'train')), n_holdout=int(sum(split != 'train')))
    return stages, records


@torch.no_grad()
def training_probe(model, snapshots):
    """Same stratified training batches and Brownian paths at the two joint-stage checkpoints."""
    x, y = snapshots
    rng = torch.Generator().manual_seed(731)
    sampler_x, sampler_y = [
        StratifiedSampler(s.cell_type, ParticleState.from_snapshot(s).weight, len(s.type_vocab), 256)
        for s in snapshots]
    values = []
    for trial in range(24):
        ix, iy = sampler_x.draw(rng), sampler_y.draw(rng)
        source = replace(x, z=x.z[ix], cell_type=x.cell_type[ix], sample_weight=sampler_x.weight)
        future = predict(model, source, [1], seed=1300 + trial)[1]
        qy = torch.nn.functional.one_hot(y.cell_type[iy], len(y.type_vocab)).to(y.z)
        values.append(float(joint_mmd_squared(model.to_work(future.z), future.weight, future.type_probs,
                            model.to_work(y.z[iy]), sampler_y.weight, qy, model.kernel_scales)))
    return values


def run(args):
    torch.set_num_threads(1)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    stages, evidence = early_splits(args.latents, args.baseline)
    vocab = tuple(sorted(set.union(*(set(s.types[s.split == 'train'].tolist()) for s in stages))))
    snapshots = tuple(s.snapshot(s.split == 'train', vocab) for s in stages)
    cfg = FitConfig(seed=17, drift='gmr_affine', hidden_dim=64, balance_types=True, batch_size=256,
                    latent_scale_mode=args.scale, kernel_scale_mode='radius', normalize_sinkhorn_by_dim=True,
                    diffusion=args.diffusion, sinkhorn_epsilon=args.epsilon, sinkhorn_iterations=48,
                    warmup_steps=300, joint_steps=400, joint_strength=args.joint_strength,
                    learning_rate=args.learning_rate)
    write_json(output / 'config.json', asdict(cfg))
    write_json(output / 'inputs.json', evidence)
    probe = {}

    def record(step, model):
        if step in (cfg.warmup_steps, cfg.warmup_steps + cfg.joint_steps):
            probe[str(step)] = training_probe(model, snapshots)
        if step and step % 100 == 0:
            print(f'{args.scale} eps={args.epsilon} diffusion={args.diffusion} step={step} '
                  f'objective={np.mean(model.history["objective"][-50:]):.5f}', flush=True)

    started = time.monotonic()
    model = fit(snapshots, cfg, on_checkpoint=record)
    save_checkpoint(model, output / 'dynamics.pt')
    training = model.training_record()
    head = float(np.mean(training['joint_mmd_squared'][:50]))
    tail = float(np.mean(training['joint_mmd_squared'][-50:]))
    gain = np.array(probe['300']) - np.array(probe['700'])
    mean_gain, se = float(gain.mean()), float(gain.std(ddof=1) / np.sqrt(len(gain)))
    write_json(output / 'training.json', dict(**training, joint_first50_mean=head, joint_last50_mean=tail,
                                              fixed_training_probe=probe, probe_mean_gain=mean_gain, probe_se=se))
    # Exercise format-6 reload and raw-coordinate prediction before computing the metrics.
    restored = load_checkpoint(output / 'dynamics.pt')
    forecast, metrics, geometry = latent_audit(stages, restored, cfg.seed)
    source = stages[0].snapshot(stages[0].split != 'train', vocab)
    expected = predict(model, source, [1], seed=cfg.seed)[1]
    for key in ('z', 'weight', 'type_probs'):
        torch.testing.assert_close(getattr(expected, key), getattr(forecast, key), rtol=0, atol=0)
    ratio = metrics['total_variance']['ratio']
    checks = dict(variance_band=0.85 <= ratio <= 1.15, training_joint_decreased=head > tail and mean_gain > 2 * se)
    write_json(output / 'metrics.json', dict(latent=metrics, train_geometry=geometry, checks=checks,
                                             reload_exact=True, train_probe_before=float(np.mean(probe['300'])),
                                             train_probe_after=float(np.mean(probe['700']))))
    print(f'{output.name} {checks} variance={ratio:.4f} joint={head:.5f}->{tail:.5f} '
          f'paired gain={mean_gain:.5f} SE={se:.5f}', flush=True)
    write_json(output / 'manifest.json', dict(stage=1, software_version=__version__, python=platform.python_version(), torch=str(torch.__version__),
               threads={k: os.environ.get(k) for k in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')},
               checkpoint_sha256=checksum(output / 'dynamics.pt'), seed=cfg.seed, train_probe_seed=731,
               probe_noise_seeds=list(range(1300, 1324)), elapsed_seconds=time.monotonic()-started,
               command=sys.argv, inputs=evidence, checks=checks))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latents', type=Path, default=CODE / 'data/latents')
    parser.add_argument('--baseline', type=Path, default=STAGE0)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale', choices=('zscore', 'isotropic'), required=True)
    parser.add_argument('--epsilon', type=float, default=6.)
    parser.add_argument('--diffusion', type=float, default=.005)
    parser.add_argument('--joint-strength', type=float, default=2.)
    parser.add_argument('--learning-rate', type=float, default=.003)
    run(parser.parse_args())
