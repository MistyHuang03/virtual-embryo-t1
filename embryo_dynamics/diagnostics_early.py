"""Audit E8.5 -> E9.5 on validation + test cells using a frozen checkpoint."""
import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import shlex
import sys

import anndata as ad
import numpy as np
import torch

from encoder_decoder_v1 import EncoderDecoder
from . import __version__
from ._early_expression import expression_audit
from .evaluate import sliced_wasserstein2, type_mass, weighted_moments
from .losses import sinkhorn_divergence
from .metrics.t1 import UPSTREAM_REVISION
from .predict import predict
from .real_t1 import CODE, Stage, checksum, write_json
from .t1_baselines import _new_run
from .train import load_checkpoint


NAMES = ('E8.5', 'E9.5')
BASELINE = CODE / 'runs/v0.7.0-real-abc-s17-r2/dynamics.pt'
BASELINE_SHA = '7c7cd68ce1b5043cf294d4ddc77e81d0fa84e676c171e9dfea474afbe6c31414'
EXPECTED_NEAREST = dict(BEC='Endothelium', Endocardium='Endothelium', Epithelium='Foregut',
                        Hepatocyte='Foregut', **{'NCC-derived': 'NCC'}, Proepicardium='JCF',
                        ST='JCF', aPHM='aSHF', pPHM='pSHF')


def load_early(data, name, time, encoder, release, stack):
    path = data / f'{name}_RNA.h5ad'
    archive = data / 'latents' / f'{name}_latents.npz'
    source_sha, latent_sha = checksum(path), checksum(archive)
    if (source_sha != release['source_files_sha256'][f'data/{path.name}']
            or latent_sha != release['files_sha256'][archive.name]):
        raise ValueError(f'{name} input checksum differs from the latent release')
    observed = ad.read_h5ad(path, backed='r')
    stack.callback(observed.file.close)
    np.testing.assert_array_equal(observed.var_names, encoder.output_genes)
    with np.load(archive, allow_pickle=False) as fields:
        np.testing.assert_array_equal(fields['source_row'], np.arange(observed.n_obs))
        np.testing.assert_array_equal(fields['barcodes'], observed.obs_names)
        np.testing.assert_array_equal(fields['celltype_raw'], observed.obs['celltype'].to_numpy())
        split = fields['split']
        if (fields['model_id'].item() != encoder.model_id
                or set(split) != {'train', 'validation', 'test'}):
            raise ValueError(f'{name}: incorrect coordinates or split')
        stage = Stage(fields['Z'], fields['celltype_coarse'], split, fields['barcodes'], time, encoder.model_id)
    info = dict(expression=str(path.resolve()), expression_sha256=source_sha,
                latents=str(archive.resolve()), latents_sha256=latent_sha, split_counts={
                    key: int(np.sum(split == key)) for key in ('train', 'validation', 'test')})
    return observed, stage, info


def training_geometry(stages):
    train = [s.z[s.split == 'train'].astype(np.float64) for s in stages]
    labels = [s.types[s.split == 'train'] for s in stages]
    center = (train[0].mean(axis=0) + train[1].mean(axis=0)) / 2
    variance = sum(((x - center) ** 2).mean(axis=0) for x in train) / 2
    isotropic = max(1e-6, np.sqrt(variance.mean()))
    scales = dict(raw=1.0, isotropic=isotropic, zscore=np.maximum(np.sqrt(variance), 1e-6))
    names = np.unique(labels[0])
    new = np.setdiff1d(labels[1], names)
    means = np.array([train[0][labels[0] == k].mean(axis=0) for k in names])
    matches = {}
    for k in new:
        endpoint = train[1][labels[1] == k].mean(axis=0)
        matches[k] = {mode: str(names[np.argmin(np.linalg.norm((means - endpoint) / scale, axis=1))])
                      for mode, scale in scales.items()}
    return dict(train_mass_per_stage=0.5, center=center.tolist(), isotropic_scale=isotropic,
                zscore_scale=scales['zscore'].tolist(), nearest_E85_train_centroid=matches,
                zscore_changes=[k for k, v in matches.items() if v['raw'] != v['zscore']])


def sinkhorn_audit(source, target, forecast, geometry):
    """Match the original audit's torch draw sequence, then reuse the large batches after scaling."""
    generator = torch.Generator().manual_seed(0)
    clouds = dict(target_self=target.z, copy_last=source.z, prediction=forecast.z)
    modes = dict(legacy_small=(64, 1., .16, 16, 1), raw=(256, 1., 20., 50, 1),
                 isotropic=(256, geometry['isotropic_scale'], 6., 48, source.z.shape[1]))
    report = {}
    for mode, (n, scale, eps, iters, divisor) in modes.items():
        # The old script consumed every 64-cell draw before the 256-cell comparisons.
        if mode == 'raw':
            large_batch_state = generator.get_state()
        elif mode == 'isotropic':
            generator.set_state(large_batch_state)
        w = target.z.new_full((n,), 1 / n)
        samples = {}
        for arm, x in clouds.items():
            samples[arm] = []
            for _ in range(5):
                if arm == 'prediction' and not torch.all(forecast.weight == forecast.weight[0]):
                    ix = torch.multinomial(forecast.weight, n, replacement=True, generator=generator)
                else:
                    ix = torch.randint(len(x), (n,), generator=generator)
                iy = torch.randint(len(target.z), (n,), generator=generator)
                # Centering the two clouds by the same vector cancels from every distance.
                cost = sinkhorn_divergence(x[ix] / scale, w, target.z[iy] / scale, w,
                                           epsilon=eps, iterations=iters)
                samples[arm].append(float(cost / divisor))
        report[mode] = dict(batch_size=n, epsilon=eps, iterations=iters, divisor=divisor,
                            samples=samples, mean={k: float(np.mean(v)) for k, v in samples.items()})
    return dict(repeats=5, seed=0, sampling='torch CPU; with replacement; each arm sampled independently',
                **report)


def centroid_displacements(source, target, forecast):
    result, too_small = {}, {}
    for j, name in enumerate(source.type_vocab):
        start, end = source.cell_type == j, target.cell_type == j
        counts = dict(n_source=int(start.sum()), n_target=int(end.sum()))
        if min(counts.values()) == 0:
            continue
        if min(counts.values()) < 20:
            too_small[name] = counts
            continue
        origin = source.z[start].mean(dim=0)
        w = forecast.weight[start]
        true_v = target.z[end].mean(dim=0) - origin
        predicted_v = (w / w.sum()) @ forecast.z[start] - origin if w.sum() > 0 else None
        cosine = None
        if predicted_v is not None and predicted_v.norm() > 0 and true_v.norm() > 0:
            cosine = float(torch.dot(predicted_v, true_v) / (predicted_v.norm() * true_v.norm()))
        result[name] = dict(**counts, cosine=cosine, true_length=float(true_v.norm()),
                            predicted_length=float(predicted_v.norm()) if predicted_v is not None else None)
    return dict(by_source_label=result, shared_below_20=too_small)


def expert_summary(motion, z, weight):
    if not hasattr(motion, 'gate_weights'):
        return None
    gates = motion.gate_weights(z)
    highest, expert = gates.max(dim=1)
    ordered, idx = highest.sort()
    median = ordered[torch.searchsorted(weight[idx].cumsum(0), highest.new_tensor(0.5))]
    values, order = gates.sort(dim=0)
    cdfs = weight[order].cumsum(dim=0).T.contiguous()
    levels = gates.new_tensor([.1, .5, .9]).expand(gates.shape[1], -1).contiguous()
    quantiles = values.T.gather(1, torch.searchsorted(cdfs, levels))
    return dict(mean_mixture_weight=(weight @ gates).tolist(),
                per_expert_q10_q50_q90=quantiles.tolist(),
                winning_fraction=torch.bincount(expert, weights=weight, minlength=gates.shape[1]).tolist(),
                median_max_weight=float(median))


@torch.no_grad()
def latent_audit(stages, fitted, seed):
    source, target = [s.snapshot(s.split != 'train', fitted.type_vocab) for s in stages]
    fitted.check_snapshot(target)
    forecast = predict(fitted, source, [1], seed=seed)[1]
    obs_mass = torch.bincount(target.cell_type, minlength=len(target.type_vocab)).to(target.z) / len(target.z)
    target_w = target.z.new_full((len(target.z),), 1 / len(target.z))
    source_w = source.z.new_full((len(source.z),), 1 / len(source.z))
    directions = torch.randn(128, target.z.shape[1], dtype=target.z.dtype,
                             generator=torch.Generator().manual_seed(0))
    directions /= directions.norm(dim=1, keepdim=True)
    truth_var = float(target.z.var(dim=0, unbiased=False).sum())
    pred_var = float(weighted_moments(forecast)[1].trace())
    geometry = training_geometry(stages)
    gates = {name: expert_summary(fitted.motion, fitted.to_work(z), w) for name, z, w in (
        ('observed_E85', source.z, source_w), ('observed_E95', target.z, target_w),
        ('predicted_E95', forecast.z, forecast.weight))}
    mass = type_mass(forecast)
    metrics = dict(total_variance=dict(source=float(source.z.var(dim=0, unbiased=False).sum()),
                                       prediction=pred_var, target=truth_var, ratio=pred_var / truth_var),
                   sliced_w2=float(sliced_wasserstein2(forecast.z, forecast.weight, target.z, target_w, directions)),
                   sw_directions=128, sw_seed=0, type_tv=float((mass - obs_mass).abs().sum() / 2),
                   type_vocab=list(target.type_vocab), predicted_type_mass=mass.tolist(),
                   observed_type_mass=obs_mass.tolist(), centroids=centroid_displacements(source, target, forecast),
                   experts=gates, sinkhorn=sinkhorn_audit(source, target, forecast, geometry))
    return forecast, metrics, geometry


def check_results(latent, geometry, checkpoint_sha, seed):
    matches = geometry['nearest_E85_train_centroid']
    checks = dict(raw_centroid_map={k: v['raw'] for k, v in matches.items()} == EXPECTED_NEAREST,
                  isotropic_preserves_map=all(v['raw'] == v['isotropic'] for v in matches.values()),
                  major_shared_classes=len(latent['centroids']['by_source_label']) == 11)
    if checkpoint_sha == BASELINE_SHA and seed == 17:
        # The reference audit published rounded quantities.
        historical = dict(target_self=40.22, copy_last=82.74, prediction=54.51)
        checks['raw_sinkhorn_audit'] = all(abs(latent['sinkhorn']['raw']['mean'][k] - v) < .006
                                           for k, v in historical.items())
        checks.update(prediction_variance=abs(latent['total_variance']['prediction'] - 138.92) <= .005,
                      target_variance=abs(latent['total_variance']['target'] - 209.03) <= .005,
                      blood_cosine=abs(latent['centroids']['by_source_label']['Blood']['cosine'] + .574) <= .0005,
                      median_max_expert=abs(latent['experts']['observed_E95']['median_max_weight'] - 1) <= .00005)
    return checks


def run(data, checkpoint, output, seed):
    torch.set_num_threads(1)
    with _new_run(output) as work, ExitStack() as stack:
        encoder = EncoderDecoder.load()
        release = json.loads((data / 'latents/manifest.json').read_text())
        opened = [load_early(data, name, i, encoder, release, stack) for i, name in enumerate(NAMES)]
        observed, stages, inputs = zip(*opened)
        checkpoint_sha = checksum(checkpoint)
        forecast, latent, geometry = latent_audit(stages, load_checkpoint(checkpoint), seed)
        checks = check_results(latent, geometry, checkpoint_sha, seed)
        print('Latent audit:', checks, flush=True)
        for stage, name in zip(stages, NAMES):
            np.save(work / f'{name}_holdout_rows.npy', np.flatnonzero(stage.split != 'train'))
        # The scorer gives each row equal mass. Uniform checkpoints retain original row order.
        z = forecast.z.numpy()
        if not torch.all(forecast.weight == forecast.weight[0]):
            rng = np.random.default_rng(seed)
            cdf = np.cumsum(forecast.weight.numpy())
            cdf /= cdf[-1]
            z = z[np.searchsorted(cdf, (np.arange(len(z)) + rng.random()) / len(z), side='right')]
        audit, expression = expression_audit(observed, stages, encoder, z, work)
        checks['finite_expression_scores'] = all(
            x is not None and np.isfinite(x) for scores in expression['raw'].values() for x in scores.values())
        write_json(work / 'early_diagnostics.json', dict(latent=latent, train_geometry=geometry,
                                                        expression=expression, data_audit=audit, checks=checks))
        command = shlex.join([sys.executable, '-m', 'embryo_dynamics.diagnostics_early', '--data',
                              str(data.resolve()), '--checkpoint', str(checkpoint.resolve()),
                              '--seed', str(seed), '--output', str(output.resolve()) + '-repeat'])
        thread_vars = ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')
        write_json(work / 'manifest.json', dict(
            version=__version__, scope='E8.5 -> E9.5 only; all split != train cells',
            inputs=dict(zip(NAMES, inputs)), checkpoint=str(checkpoint.resolve()), checkpoint_sha256=checkpoint_sha,
            decoder_id=encoder.model_id, scorer_revision=UPSTREAM_REVISION, prediction_seed=seed,
            source_files_sha256={f: checksum(CODE / 'embryo_dynamics' / f) for f in
                                 ('diagnostics_early.py', '_early_expression.py', 'metrics/t1.py')},
            python=platform.python_version(), dependencies={k: version(k) for k in
                ('torch', 'numpy', 'scipy', 'scikit-learn', 'anndata', 'h5py', 'pandas')},
            threads={k: os.environ.get(k) for k in thread_vars},
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
            reproduce='env ' + ' '.join(k + '=1' for k in thread_vars)
                      + ' PYTHONPATH=' + shlex.quote(str(CODE)) + ' ' + command,
            status='passed' if all(checks.values()) else 'failed'))
    if not all(checks.values()):
        raise SystemExit('Failed audit checks; see early_diagnostics.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=CODE / 'data')
    parser.add_argument('--checkpoint', type=Path, default=BASELINE)
    parser.add_argument('--output', type=Path, required=True, help='New isolated run directory')
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    run(args.data, args.checkpoint, args.output, args.seed)
