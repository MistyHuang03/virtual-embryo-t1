"""Frozen Route6 design and the historical comparison chain."""
from . import stage5_v087_protocol as shared
from .real_t1 import CODE
from .stage4 import STAGE3, TABLE
from .stage5 import BATCHES, S4
from .stage5_v087_protocol import BRANCHES, CP10K, OUTPUTS, TRAINS, forecast_job, require

EARLY = CODE / 'runs/v0.8.7-route6-calibration'
OUTPUT = CODE / 'runs/v0.8.7-ebc-eval'
ARMS = {branch: f'Route2-B-EBC-{branch}' for branch in BRANCHES}

# Preserve the original decisions as evidence, without importing their candidate configurations.
FAILURES = {
    'v0.8.7-stage3/lr-selection.json': 'b0d04c0ab8a52307ebcf7c04fbefb7f7a0a79626e5cb3fda0f8ec236e101173b',
    'v0.8.7-stage3-source-type-r2/lr-selection.json': 'f634c6b4a24aa03b24345199d436ff3232377d9f4e287208a11f4752d76a1743',
    'v0.8.7-stage3-v2/state.json': 'aa5a28546c12f8bdea6c26eee94f6317f8ed108f0c2cd8ee64dd70a017106b23',
    'v0.8.7-stage3-v2/model-audit.json': '0c92ec8d9e7392518909c9710b00fa8580d02296f8357ff42c61bf013c06ad63',
    'v0.8.7-stage3a-independent/qualification.json': '417f2415ab87f4f9af105a6726aff3ed93687a802585862c0b52a0c2dd1d539d',
    'v0.8.7-route4-precheck/decision.json': '8e333bcf8cdf6cd6b73bc2d7c1b824e1ff1848599a6772f8676797f6a6ef223b',
    'v0.8.7-route5-affine/decision.json': '5a1fe90d3a2cdd86dbf49bd3d1ddc57cc17cbcf9c58ff1e0192b968ec760ffe3',
}


def jobs(early_root):
    plan = shared.comparison_jobs()
    for branch, arm in ARMS.items():
        for train in TRAINS:
            prior = STAGE3 / 'release' / f'formal-{train}-{branch}.pt'
            for seed in OUTPUTS:
                job = forecast_job(arm, train, seed, prior, cp=CP10K)
                plan.append(dict(job, calibration=f'{train}-{branch}'))
    return plan


def protocol(early_root):
    return dict(shared.protocol(early_root), family='3B-EBC', groups=7, predictions=41, paired_scores=123,
                archived_predictions=14, new_predictions=27, candidates=list(ARMS.values()),
                finalist_rule='B* plus main-gate EBC arms with strictly higher eval23 mean than B*. '
                              'Rank by descending overall score, ascending MMD2, then ascending arm name.',
                endpoint='One undamped prior day, locked empirical Bayes correction of raw z; prior mass '
                         'and original inference, systematic resampling and decoder sampling streams.',
                round_disclosure='Independent preregistered Route6 refinement after the historical E10.5 review.')


def evidence(early_root, root, *, create_snapshot=False):
    from .stage5_ebc_qualification import passed_decision, qualification
    from .stage5_ebc_source import snapshot

    require(early_root == EARLY.resolve(), 'Wrong Route6 evidence directory')
    inputs = shared.Inputs(extra_data_files=[CODE / 'data/latents/manifest.json'])
    decision = passed_decision(inputs, early_root)
    plan = jobs(early_root)
    early, models, decoder, target = shared.comparison_evidence(
        inputs, plan, extra_models=[f'formal-{t}-zero.pt' for t in TRAINS])
    history = inputs.json(shared.HISTORY/'freeze.json', shared.HISTORICAL_SEAL)['file_hashes']
    for path in (STAGE3/'freeze.json', S4/'release.json', S4/'freeze.json', S4/TABLE,
                 CODE/'encoder_decoder_v1/encoder_decoder.py'):
        inputs.add(path, history[shared.key(path)])
    # The task-1 replication is shared with the historical CP10K arm.
    shared.task1_evidence(inputs, shared.SHARED_TASK1.parent, early, models, decoder)
    inputs.add(shared.SHARED_TASK1, shared.SHARED_TASK1_SHA256)
    for name, digest in FAILURES.items():
        inputs.add(CODE / 'runs' / name, digest)
    for batch in BATCHES:
        for j in plan:
            if j['archived']:
                # Bind published bytes without parsing any historical score during freeze/generation.
                inputs.add(shared.HISTORY / batch / (j['id'] + '.json'))
    accepted = qualification(inputs, early_root, early, models, decoder, decision=decision)
    return dict(file_hashes=inputs.hashes, jobs=plan, target_sha256=target, qualification=accepted,
                registered_source_sha256=snapshot(root, early_root, create=create_snapshot))


def locked(root):
    return shared.verify_design(root, EARLY, protocol, jobs, lambda early: evidence(early, root))


def freeze(root):
    from .stage5_ebc_source import ARCHIVE
    return shared.seal_design(root, EARLY, EARLY, protocol,
                              lambda early: evidence(early, root, create_snapshot=not (root/'freeze.json').exists()),
                              lambda dest, early: locked(dest), artifacts=(ARCHIVE,))
