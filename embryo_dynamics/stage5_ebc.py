"""Seal, generate, score and report the independent Route6 paired experiment."""
import argparse
import fcntl
import os
from pathlib import Path

from .route6_protocol import THREADS

if __name__ == '__main__':
    for variable in THREADS:
        os.environ[variable] = '1'

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from . import stage5_ebc_protocol as design
from . import stage5_ebc_score as results
from . import stage5_v087_predictions as predictions
from . import stage5_v087_score as scoring
from .route6_model import prior_prediction
from .stage5_ebc_source import registered_loader
from .stage5_v087_protocol import require
from .stage5_v087_selection import B0, CP


def endpoint_provider(qualified_branch):
    branches = {}

    def endpoint(f, job, prior, source, inference_seed):
        name = job['calibration']
        branch = job['arm'].removeprefix('Route2-B-EBC-')
        if name not in branches:
            branches[name] = qualified_branch(job['train_seed'], branch)
        model = branches[name]
        require(source.time == 1 and model.gamma == f['qualification']['gamma']
                and source.representation_id == model.prior.representation_id
                and source.type_vocab == model.prior.type_vocab, 'Wrong calibrated model, gamma or source')
        base = prior_prediction(prior, source, inference_seed)
        out = model.forecast(source, inference_seed)
        np.testing.assert_array_equal(out.weight.numpy(), base.weight.numpy())
        np.testing.assert_array_equal(out.type_probs.numpy(), base.type_probs.numpy())
        return out, dict(prior_latent_hash=predictions.array_hash(base.z.numpy()),
                         prior_latent_variance=predictions.latent_variance(base.z.numpy()),
                         calibration_sha256=f['qualification']['fits'][name], gamma=model.gamma)
    return endpoint


def check_pairs(f, entries):
    for j in f['jobs']:
        current = entries[j['id']]
        if j.get('calibration'):
            require(current['gamma'] == f['qualification']['gamma'] and
                    current['calibration_sha256'] == f['qualification']['fits'][j['calibration']],
                    'Calibrated forecast from another fit')
        if j['arm'] in (CP, design.ARMS['growth']):
            old = entries[f"{B0}-t{j['train_seed']}-s{j['seed']}"]
            latent = 'prior_latent_hash' if j.get('calibration') else 'latent_hash'
            require(current[latent] == old['latent_hash'] and
                    all(current[k] == old[k] for k in ('inference_seed', 'ancestor_hash', 'weight_hash')),
                    'Archived B0 prior, mass or ancestry mismatch')


def generate(root):
    f, seal = design.locked(root)
    with registered_loader(root, design.EARLY, f['registered_source_sha256']) as loader:
        predictions.generate_forecasts(root, f, seal, endpoint=endpoint_provider(loader), check_pairs=check_pairs)


def verified_predictions(root):
    f, seal = design.locked(root)
    entries, manifest = predictions.ready(root, f, seal)
    check_pairs(f, entries)
    return f, seal, entries, manifest


def score(root):
    scoring.score_predictions(root, *verified_predictions(root))


def report(root):
    return scoring.report_predictions(root, *verified_predictions(root), results.summarize, results.markdown,
                                      results.reproduce)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = dict(freeze=design.freeze, generate=generate, score=score, report=report)
    parser.add_argument('action', choices=actions)
    parser.add_argument('--output', type=Path, default=design.OUTPUT)
    args = parser.parse_args(argv)
    root = args.output.resolve()
    if args.action == 'freeze':
        root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'Another evaluation action is running in {root}')
        for name in THREADS:
            os.environ[name] = '1'
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        with threadpool_limits(limits=1):
            actions[args.action](root)
    finally:
        os.close(fd)


if __name__ == '__main__':
    main()
