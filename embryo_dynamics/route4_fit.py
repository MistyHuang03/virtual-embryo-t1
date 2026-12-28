"""Fit sealed Route 4 configurations on early training rows only."""
from pathlib import Path
import sys
import time
from .route4_protocol import ARMS, CODE, ROOT, SHA, STAGES, check_seed, digest, isolate, read, registration, save

if __name__ == '__main__':
    isolate()

import hashlib
import numpy as np
import torch
from .route4_model import Flow, fit_growth, fit_motion, geometry, minibatch_plans, radii


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def training_rows():
    train, info = [], {}
    for stage in STAGES:
        with np.load(CODE/f'data/latents/{stage}_latents.npz', allow_pickle=False) as data:
            rows = np.flatnonzero(data['split'] == 'train')
            z = data['Z'][rows]
            train.append(torch.from_numpy(z))
            info[stage] = dict(n_train=len(rows), ordered_train_row_sha256=array_sha(rows),
                               coordinates_sha256=array_sha(z), model_id=data['model_id'].item())
    return train, info


def restore(path):
    item = torch.load(path, map_location='cpu', weights_only=True)
    check_seed(item['seed'])
    if item['protocol'] != SHA or item['arm'] not in ARMS:
        raise ValueError('Unrecognized Route4 checkpoint')
    state = item['state']
    model = Flow(state['center'], state['scale'], growth=item['arm'] == 'growth')
    model.load_state_dict(state, strict=True)
    return model.eval(), item


def write_checkpoint(folder, arm, model, seed, point, probe):
    path = folder / (arm + '.pt')
    tmp = path.with_suffix('.partial')
    torch.save(dict(protocol=SHA, seed=seed, point=point, arm=arm, state=model.state_dict()), tmp)
    tmp.replace(path)
    restored, _ = restore(path)
    original, copied = model.forecast(probe), restored.forecast(probe)
    for a, b in zip(original, copied):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    return dict(sha256=digest(path), train_probe_exact=True,
                probe_sha256=[array_sha(x.numpy()) for x in copied])


def allowed_points(p, seed):
    check_seed(seed)
    if seed == p['seeds']['primary']:
        return p['grid']
    from .route4_score import finalists
    names = finalists(p)
    return [point for point in p['grid'] if point['id'] in names]


def prepare(p, seed):
    points = allowed_points(p, seed)
    if not points:
        raise RuntimeError('No eligible configurations for this seed')
    train, info = training_rows()
    center, scale = geometry(train)
    work = [(x - center) / scale for x in train]
    radius = [radii(w) for w in work]
    root = ROOT/f'seed-{seed}'
    root.mkdir(exist_ok=True)
    save(root/'train-inputs.json', dict(train=info, center=center.tolist(), scale=float(scale),
             k16_radius_sha256=[array_sha(r) for r in radius], seeds=seed, protocol=SHA))
    for alpha in sorted({p['alpha'] for p in points}):
        plan = None
        for point in (q for q in points if q['alpha'] == alpha):
            folder = root/point['id']
            folder.mkdir(exist_ok=True)
            record = folder/'training.json'
            if record.exists():
                old = read(record)
                if old['point'] != point or old['seed'] != seed or old['protocol'] != SHA:
                    raise ValueError('Training receipt mismatch')
                if not all(digest(folder/f'{a}.pt') == old['weights'][a]['sha256'] for a in ARMS):
                    raise ValueError('Checkpoint mismatch')
                continue
            if plan is None:
                t0 = time.monotonic()
                plan = minibatch_plans(work, radius, alpha, seed)
                plan_sha = array_sha(plan.numpy())
                plan_seconds = time.monotonic() - t0
            started = time.monotonic()
            model, motion = fit_motion(center, scale, work, plan, point, seed)
            zero = write_checkpoint(folder, 'zero', model, seed, point, train[0][:256])
            motion_seconds = time.monotonic() - started
            started = time.monotonic()
            growth = fit_growth(model, work, seed)
            grown = write_checkpoint(folder, 'growth', model, seed, point, train[0][:256])
            save(record, dict(point=point, seed=seed, protocol=SHA, plan_indices_sha256=plan_sha,
                              plan_build_seconds_per_alpha=plan_seconds, motion_seconds=motion_seconds,
                              growth_seconds=time.monotonic()-started, weights=dict(zero=zero,growth=grown),
                              columns=['total','bidirectional_FM','cycle','kinetic'], motion=motion,
                              growth_mse=growth))
            print(seed, point['id'], 'checkpoints reloaded', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    prepare(registration(), int(sys.argv[1]) if len(sys.argv)>1 else 17)
