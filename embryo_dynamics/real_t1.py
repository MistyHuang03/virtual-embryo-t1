"""Run the paired A/B/C comparison on the real T1 expression files."""
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import anndata as ad
import numpy as np
import pandas as pd
import torch

from encoder_decoder_v1 import EncoderDecoder
from . import __version__
from .contracts import Snapshot
from .metrics.__main__ import PANEL_SHA256, read_expression
from .metrics.t1 import T1Scorer, UPSTREAM_REVISION
from .predict import predict
from .train import FitConfig, fit, load_checkpoint, save_checkpoint


CODE = Path(__file__).resolve().parents[1]
ARMS = ('A_copy_last', 'B_decode_only', 'C_dynamics_decode')


def checksum(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


@dataclass
class Stage:
    z: np.ndarray
    types: np.ndarray
    split: np.ndarray
    barcodes: np.ndarray
    time: int
    model_id: str

    def snapshot(self, rows, vocab):
        lookup = {name: i for i, name in enumerate(vocab)}
        labels = torch.tensor([lookup[name] for name in self.types[rows]], dtype=torch.long)
        return Snapshot(torch.from_numpy(self.z[rows]).double(), labels, self.time,
                        self.model_id, vocab)


def encode_stage(data_dir, name, time, encoder, manifest):
    path = data_dir / f'{name}_RNA.h5ad'
    archive = data_dir / 'latents' / f'{name}_latents.npz'
    source_sha = checksum(path)
    if source_sha != manifest['source_files_sha256'][f'data/{path.name}']:
        raise ValueError(f'{path.name}: source digest does not match the annotation release')
    if checksum(archive) != manifest['files_sha256'][archive.name]:
        raise ValueError(f'{archive.name}: annotation digest mismatch')
    data = ad.read_h5ad(path, backed='r')
    try:
        with np.load(archive, allow_pickle=False) as annotation:
            if annotation['model_id'].item() != encoder.model_id:
                raise ValueError(f'{name}: latent and encoder IDs differ')
            barcodes = data.obs_names.to_numpy(dtype=str)
            np.testing.assert_array_equal(barcodes, annotation['barcodes'])
            np.testing.assert_array_equal(data.obs['celltype'].to_numpy(dtype=str),
                                          annotation['celltype_raw'])
            np.testing.assert_array_equal(annotation['source_row'], np.arange(data.n_obs))
            # The released .X is already normalized over all genes. Read only encoder columns.
            cols = np.sort(data.var_names.get_indexer(encoder.input_genes))
            if cols[0] < 0 or not data.var_names.is_unique:
                raise ValueError(f'{name}: missing or duplicate encoder genes')
            z = encoder.encode(data.X[:, cols], data.var_names[cols])
            old = annotation['Z']
            np.testing.assert_allclose(z, old, rtol=2e-5, atol=5e-5)
            split = annotation['split']
            if not set(split) <= {'train', 'validation', 'test'}:
                raise ValueError(f'{name}: unrecognized split')
            stage = Stage(z, annotation['celltype_coarse'], split, barcodes, time, encoder.model_id)
            evidence = dict(source_sha256=source_sha, shape=list(data.shape),
                            train_rows=int(np.sum(split == 'train')),
                            encoded_max_abs_diff=float(np.max(np.abs(z - old))))
    finally:
        data.file.close()
    return stage, evidence


def loaded_rows(path, nrows, expected):
    rows = np.load(path, allow_pickle=False)
    if (rows.shape != (expected,) or rows.dtype.kind not in 'iu' or
            rows.min() < 0 or rows.max() >= nrows or len(np.unique(rows)) != expected):
        raise ValueError(f'{path}: expected {expected} unique valid zero-based row indices')
    return rows


def write_arm(folder, name, matrix, panel, barcodes):
    obs = pd.DataFrame({'E9.5_source_barcode': barcodes}, index=[f'p{i}' for i in range(len(barcodes))])
    data = ad.AnnData(matrix, obs=obs, var=pd.DataFrame(index=panel))
    data.write_h5ad(folder / f'{name}.h5ad', compression='lzf')


def run(args):
    folder, data_dir = args.output, args.data
    folder.mkdir(parents=True, exist_ok=False)
    if bool(args.reference_rows) != bool(args.target_rows):
        raise ValueError('Provide both reference and target row files together')
    encoder = EncoderDecoder.load()
    panel = list(encoder.output_genes)
    panel_bytes = ('\n'.join(panel) + '\n').encode()
    if sha256(panel_bytes).hexdigest() != PANEL_SHA256:
        raise ValueError('Decoder output does not match the ordered T1:val gene panel')
    (folder / 'T1__val.genes.txt').write_bytes(panel_bytes)
    manifest = json.loads((data_dir / 'latents/manifest.json').read_text())
    early, early_info = encode_stage(data_dir, 'E8.5', 0, encoder, manifest)
    last, last_info = encode_stage(data_dir, 'E9.5', 1, encoder, manifest)
    print('Re-encoded both source stages and checked all latent rows.', flush=True)
    vocab = tuple(sorted(set(early.types.tolist()) | set(last.types.tolist())))
    train = tuple(stage.snapshot(stage.split == 'train', vocab) for stage in (early, last))
    config = FitConfig(drift='gmr_affine', seed=args.seed, hidden_dim=64, diffusion=0.01)
    fitted = fit(train, config)
    checkpoint = folder / 'dynamics.pt'
    save_checkpoint(fitted, checkpoint)
    write_json(folder / 'training.json', fitted.training_record())
    print('Trained and saved the E8.5/E9.5 zero-growth GMR.', flush=True)

    # Reference selection and target selection use independent random streams.
    ref_rng, target_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(
        args.split_seed).spawn(2))
    nref, ntruth = 1706, 1249
    if args.reference_rows:
        ref_rows = loaded_rows(args.reference_rows, len(last.z), nref)
    else:
        pool = np.flatnonzero(last.split != 'train')
        ref_rows = np.sort(ref_rng.choice(pool, nref, replace=False))
    ref_file = folder / 'E9.5_reference_rows.npy'
    np.save(ref_file, ref_rows)
    source = last.snapshot(ref_rows, vocab)
    future = predict(load_checkpoint(checkpoint), source, [2], seed=args.seed)[2]
    if future.representation_id != encoder.model_id or not torch.all(future.weight == future.weight[0]):
        raise ValueError('Direct decoding requires matching coordinates and equal particle weights')
    z_future = future.z.detach().numpy()
    np.savez_compressed(folder / 'forecast.npz', Z=z_future, weight=future.weight.numpy(),
                        type_probs=future.type_probs.numpy(), type_vocab=vocab,
                        source_row=ref_rows, model_id=encoder.model_id, time=future.time)
    reference = read_expression(data_dir / 'E9.5_RNA.h5ad', panel, ref_file)
    barcodes = last.barcodes[ref_rows]
    write_arm(folder, ARMS[0], reference, panel, barcodes)
    write_arm(folder, ARMS[1], encoder.decode(last.z[ref_rows]), panel, barcodes)
    write_arm(folder, ARMS[2], encoder.decode(z_future), panel, barcodes)
    print('Wrote A/B/C. Opening the E10.5 target for evaluation.', flush=True)

    target_path = data_dir / 'E10.5_RNA.h5ad'
    truth_data = ad.read_h5ad(target_path, backed='r')
    try:
        if args.target_rows:
            truth_rows = loaded_rows(args.target_rows, truth_data.n_obs, ntruth)
        else:
            truth_rows = np.sort(target_rng.choice(truth_data.n_obs, ntruth, replace=False))
        target_shape = list(truth_data.shape)
        truth_barcodes = truth_data.obs_names[truth_rows].to_numpy(dtype=str)
    finally:
        truth_data.file.close()
    target_file = folder / 'E10.5_target_rows.npy'
    np.save(target_file, truth_rows)
    np.savez_compressed(folder / 'working_cells.npz', reference_barcodes=barcodes,
                        target_barcodes=truth_barcodes)
    target = read_expression(target_path, panel, target_file)
    scorer = T1Scorer(target, reference, seed=0)
    scores = {}
    for name in ARMS:
        saved = read_expression(folder / f'{name}.h5ad', panel, submitted=True)
        scores[name] = scorer.raw(saved)
        print(name, scores[name], flush=True)

    protocol = 'user-supplied-rows' if args.reference_rows else 'local-heldout-E9.5-random-E10.5'
    write_json(folder / 'manifest.json', dict(
        version=__version__, protocol=protocol, data_dir=str(data_dir.resolve()),
        decoder_id=encoder.model_id, panel_sha256=PANEL_SHA256, scorer_revision=UPSTREAM_REVISION,
        fit=asdict(config), predict_seed=args.seed, split_seed=args.split_seed, score_seed=0,
        reference_rows_source=str(args.reference_rows or 'sample without replacement from E9.5 validation+test'),
        target_rows_source=str(args.target_rows or 'sample without replacement from full E10.5'),
        reference_train_overlap=int(np.sum(last.split[ref_rows] == 'train')),
        reference_count=nref, target_count=ntruth, type_vocab=vocab,
        input_stages={'E8.5':early_info,'E9.5':last_info,'E10.5':dict(
            shape=target_shape, source_sha256=checksum(target_path))},
        python=platform.python_version(), dependencies={k:version(k) for k in [
            'torch','numpy','scipy','scikit-learn','anndata','h5py','pandas']},
        workflow_sha256=checksum(__file__)))
    write_json(folder / 'metrics.json', dict(protocol=protocol, raw=scores,
                                              n_true_up=len(scorer.up), n_true_down=len(scorer.down)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=CODE / 'data')
    parser.add_argument('--output', type=Path, required=True, help='New isolated run directory')
    parser.add_argument('--seed', type=int, default=17, help='Training and forecast seed')
    parser.add_argument('--split-seed', type=int, default=20261207)
    parser.add_argument('--reference-rows', type=Path, help='Ordered E9.5 zero-based .npy indices')
    parser.add_argument('--target-rows', type=Path, help='Ordered E10.5 zero-based .npy indices')
    torch.set_num_threads(1)
    run(parser.parse_args())
