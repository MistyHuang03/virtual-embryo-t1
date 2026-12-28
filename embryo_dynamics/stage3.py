"""Stage 3 latent fits on training rows and gates on the exact stage-0 holdout."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from .contracts import ParticleState
from .diagnostics_early import centroid_displacements
from .evaluate import sliced_wasserstein2, weighted_moments
from .growth.estimate import GrowthFitConfig
from .growth.joint import fit_joint_growth
from .predict import predict
from .real_t1 import CODE, checksum, write_json
from .stage1 import STAGE0, early_splits
from .train import FitConfig, fit, save_checkpoint, load_checkpoint


def inputs(data):
    stages, records = early_splits(data / 'latents', STAGE0)
    vocab = tuple(sorted(set.union(*(set(s.types[s.split == 'train']) for s in stages))))
    train = tuple(s.snapshot(s.split == 'train', vocab) for s in stages)
    held = tuple(s.snapshot(s.split != 'train', vocab) for s in stages)
    return train, held, records


class LatentGate:
    def __init__(self, held):
        self.x, self.y = held
        z = self.y.z
        self.dirs = torch.nn.functional.normalize(
            torch.randn(128, z.shape[1], dtype=z.dtype, generator=torch.Generator().manual_seed(0)), dim=1
        )
        self.wy = ParticleState.from_snapshot(self.y).weight
        self.copy_sw = self.sw(self.x.z, ParticleState.from_snapshot(self.x).weight)
        self.var = float(z.var(dim=0, unbiased=False).sum())

    def sw(self, z, w):
        return float(sliced_wasserstein2(z, w, self.y.z, self.wy, self.dirs))

    def measure(self, forecast):
        ratio = float(weighted_moments(forecast)[1].trace()) / self.var
        sw = self.sw(forecast.z, forecast.weight)
        by_type = centroid_displacements(self.x, self.y, forecast)['by_source_label']
        cosines = {k: v['cosine'] for k, v in by_type.items()}
        if len(cosines) != 11 or any(v is None for v in cosines.values()):
            raise ValueError('Expected eleven measurable shared centroid displacements')
        return dict(
            variance_ratio=ratio,
            sw=sw,
            copy_sw=self.copy_sw,
            cosines=cosines,
            ess=forecast.diagnostics['ess'],
            passed=0.85 <= ratio <= 1.15 and sw < self.copy_sw and min(cosines.values()) > 0,
        )


def rank(m):
    """Prioritize satisfied hard conditions, then variance band error, worst class, and SW."""
    ratio = m['variance_ratio']
    return (
        int(not 0.85 <= ratio <= 1.15)
        + sum(v <= 0 for v in m['cosines'].values())
        + int(m['sw'] >= m['copy_sw']),
        max(0.85 - ratio, ratio - 1.15, 0),
        -min(m['cosines'].values()),
        m['sw'],
    )


def save_arm(path, model, gate, mode, variants):
    path.mkdir()
    save_checkpoint(model, path / 'dynamics.pt')
    restored = load_checkpoint(path / 'dynamics.pt')
    scores = {}
    for key, use_source in variants.items():
        opts = dict(seed=17, mode=mode, source_type_first_day=use_source)
        pred = predict(restored, gate.x, [1], **opts)[1]
        other = predict(model, gate.x, [1], **opts)[1]
        for field in ('z', 'weight', 'type_probs'):
            torch.testing.assert_close(getattr(pred, field), getattr(other, field), rtol=0, atol=0)
        scores[key] = gate.measure(pred)
    write_json(path / 'latent.json', scores)
    write_json(path / 'training.json', model.training_record())
    write_json(path / 'config.json', asdict(model.config))
    return scores


def train_expression_target(data, train):
    from contextlib import ExitStack
    from encoder_decoder_v1 import EncoderDecoder
    from .diagnostics_early import load_early, NAMES
    from .drift.expression_mean import FrozenMeanChange

    encoder = EncoderDecoder.load()
    means = []
    release = json.loads((data / 'latents/manifest.json').read_text())
    with ExitStack() as stack:
        for i, name in enumerate(NAMES):
            obs, stage, _ = load_early(data, name, i, encoder, release, stack)
            rows = np.flatnonzero(stage.split == 'train')
            np.testing.assert_array_equal(stage.z[rows], train[i].z.numpy())
            parts = []
            matrix = obs.X
            for j in range(0, obs.n_vars, 256):
                block = matrix[:, j : j + 256].tocsr()[rows]
                parts.append(np.asarray(block.sum(axis=0, dtype=np.float64)).ravel() / len(rows))
            means.append(np.concatenate(parts))
    return FrozenMeanChange(encoder, means[1] - means[0])


def fit_growth_branch(model, train, seed, fine_lr):
    weights = torch.where(
        torch.bincount(train[0].cell_type, minlength=len(model.type_vocab)) > 0, 1.0, 5.0)
    gc = GrowthFitConfig(ansatz='type_constant', cap=0.5, steps=40, learning_rate=0.02,
                         type_penalty_weights=tuple(weights.tolist()))
    fitted = fit_joint_growth(model, train, gc, seed=seed, feature_count=32, drift_learning_rate=fine_lr)
    return fitted, dict(**asdict(gc), feature_count=32, drift_learning_rate=fine_lr)


def fit_b(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    train, held, records = inputs(args.data)
    write_json(out / 'inputs.json', records)
    gate = LatentGate(held)
    cfg = FitConfig(
        drift='type_dissipative',
        seed=args.seed,
        latent_scale_mode=args.scale,
        hidden_dim=64,
        batch_size=256,
        balance_types=True,
        kernel_scale_mode='radius',
        normalize_sinkhorn_by_dim=True,
        sinkhorn_epsilon=6.0,
        sinkhorn_iterations=48,
        diffusion=0.005,
        warmup_steps=300,
        joint_steps=400,
        joint_strength=1.0,
        dissipative_kappa=args.kappa,
        proxy_strength=args.proxy,
        source_type_first_day=args.onehot,
        expr_mean_loss_weight=args.expr_mean_loss_weight,
        learning_rate=args.learning_rate,
    )
    started = time.monotonic()
    expr = train_expression_target(args.data, train) if cfg.expr_mean_loss_weight else None
    if args.from_zero:
        model = load_checkpoint(args.from_zero)
        if model.config != cfg or model.growth is not None:
            raise ValueError('Warm-start checkpoint must match the selected zero-drift configuration')
    else:
        model = fit(train, cfg, expression_target=expr)
    variants = dict(dynamic=False, source=True) if args.seed == 17 else dict(selected=args.onehot)
    scores = save_arm(out / 'zero', model, gate, 'extrapolate', variants)
    print(
        out.name,
        'zero',
        [(k, v['variance_ratio'], min(v['cosines'].values())) for k, v in scores.items()],
        flush=True,
    )
    if args.with_growth:
        fine_lr = min(0.0003, cfg.learning_rate)
        model, growth_config = fit_growth_branch(model, train, args.seed, fine_lr)
        scores = save_arm(out / 'growth', model, gate, 'extrapolate', variants)
        write_json(out / 'growth/fit-config.json', growth_config)
    write_json(out / 'completed.json', dict(seconds=time.monotonic() - started, seed=args.seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=CODE / 'data')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--scale', choices=['isotropic', 'zscore'], default='zscore')
    parser.add_argument('--kappa', type=float, default=0.05)
    parser.add_argument('--proxy', type=float, default=0.1)
    parser.add_argument('--with-growth', action='store_true')
    parser.add_argument('--expr-mean-loss-weight', type=float, default=0.0)
    parser.add_argument('--learning-rate', type=float, default=0.003)
    parser.add_argument('--from-zero', type=Path)
    parser.add_argument('--onehot', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit_b(args)


if __name__ == '__main__':
    main()
