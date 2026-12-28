"""Read-only admission of the registered Route6 development and six formal calibration records."""
from pathlib import Path

import numpy as np

from . import route6_protocol as r6
from .real_t1 import CODE
from .stage3_expression import check_expression
from .stage5_v087_predictions import array_hash
from .stage5_v087_protocol import BRANCHES, CP10K, SHARED_TASK1, TRAINS, key, require

REGISTRATION = 'dcb95805df1aa2925ac25ebc9c0e42e40a17b8052ca6c3fb1e22388168f1b735'
DECISION = '1531d44e59e6f42683d6a5c9196d690b028ebc07511b6a8794a6b00adc90e9f1'


def expression_checks(expr, controls):
    scores, css = expr['scores'], expr['css_controls']
    require(np.isfinite([*scores.values(), *css.values(), *controls['copy'].values(),
                         controls['truth_rate'], expr['cp10k_median'], expr['cp10k_max_error']]).all()
            and abs(expr['cp10k_median'] - CP10K) < 1 and 0 <= expr['cp10k_max_error'] < 1,
            'Invalid early expression or CP10K evidence')
    flags = check_expression(scores, css, controls['copy'], controls['truth_rate'])
    require(expr['checks'] == flags and expr['passed'] is all(flags.values()), 'False early expression flags')
    return flags


def controls_for(record, split, registration):
    controls = record(f'{split}/controls.json')
    require((controls['decoder'], controls['output_genes_sha256'], controls['predict_seed'],
             controls['output_seed'], controls['score_seed'], controls['target_sum'], controls['positive_mode'],
             controls['batch_size']) == (registration['decoder_id'],
             registration['inputs']['encoder_decoder_v1/model/output_genes.txt'], 17, 17, 0, CP10K, 'sample', 64),
            'Wrong early decoder or score streams')
    for stage in r6.STAGES:
        rec = controls['inputs'][stage]
        for kind, file in [('expression', f'data/{stage}_RNA.h5ad'), ('latents', f'data/latents/{stage}_latents.npz')]:
            require(rec[kind+'_sha256'] == registration['inputs'][file], 'Different expression or latent archive')
    return controls


def verify_registration(inputs, root, decoder):
    path = root/'registration.json'
    reg = inputs.json(path, REGISTRATION)
    inputs.add(root/'registration.sha256')
    require((root/'registration.sha256').read_text().split() == [REGISTRATION, 'registration.json']
            and reg['rules'] == r6.RULES and reg['decoder_id'] == decoder, 'Wrong Route6 registration')
    # These registered modules are also imported by the later evaluation in its own process.
    for name in ('embryo_dynamics/route6_protocol.py', 'embryo_dynamics/route6_model.py',
                 'embryo_dynamics/stage3_expression.py', 'encoder_decoder_v1/encoder_decoder.py',
                 'encoder_decoder_v1/__init__.py'):
        inputs.add(CODE/name, reg['code'][name])
    allowed = {*r6.FIXED, *r6.data_files(), r6.STAGE0/'early_diagnostics.json',
               *(r6.prior_path(s, b) for s in (17, *TRAINS) for b in BRANCHES),
               *(CODE/'encoder_decoder_v1/model'/s for s in ('model.npz','metadata.json','selected_genes.txt','output_genes.txt'))}
    require(set(reg['inputs']) == {key(p) for p in allowed}, 'Unexpected Route6 registered inputs')
    for p in allowed:
        inputs.add(p, reg['inputs'][key(p)])
    return reg


def verify_rows(root, artifacts, record):
    """Check training, seed-17 validation and fixed formal holdouts against the original ordered latents."""
    require('train-rows.npz' in artifacts, 'Missing sealed training rows')
    controls = {split: record(f'{split}/controls.json') for split in ('validation', 'stage0')}
    with np.load(root/'train-rows.npz', allow_pickle=False) as train:
        for stage in r6.STAGES:
            with np.load(CODE/f'data/latents/{stage}_latents.npz', allow_pickle=False) as raw:
                partition = raw['split']
                idx = np.flatnonzero(partition == 'train')
                for k, expected in [('rows', idx), ('barcodes', raw['barcodes'][idx]),
                                    ('types', raw['celltype_coarse'][idx])]:
                    np.testing.assert_array_equal(train[f'{stage}_{k}'], expected)
                for split in controls:
                    rel = f'{split}/{stage}-rows.npz'
                    require(rel in artifacts, 'Missing sealed early working rows')
                    idx = np.flatnonzero(partition == 'validation' if split == 'validation' else partition != 'train')
                    if split == 'stage0':
                        np.testing.assert_array_equal(idx, np.load(r6.STAGE0/f'{stage}_holdout_rows.npy',
                                                                   allow_pickle=False))
                    with np.load(root/rel, allow_pickle=False) as work:
                        np.testing.assert_array_equal(work['rows'], idx)
                        for field, column in [('barcodes','barcodes'), ('types','celltype_coarse'), ('z','Z'),
                                              ('split','split')]:
                            np.testing.assert_array_equal(work[field], raw[column][idx])
                        proof = controls[split]['inputs'][stage]
                        require(array_hash(work['rows']) == proof['rows_sha256'] and
                                array_hash(work['barcodes']) == proof['barcodes_sha256'],
                                'Early expression controls used different working rows')


def model_lock(inputs, root, record, split, seeds, gamma, registration):
    lock = record(f'{split}-lock.json')
    names = {f'{s}-{arm}' for s in seeds for arm in BRANCHES}
    require(lock['registration'] == REGISTRATION and set(lock['models']) == names and
            lock['gammas'] == ([gamma] if gamma is not None else list(r6.GAMMAS)) and
            lock['selection_sha256'] == (inputs.add(root/'gamma-lock.json') if gamma is not None else None),
            'Missing or mismatched early fit lock')
    inputs.add(root/'train-rows.npz', lock['train_rows'])
    for name in sorted(names):
        seed, arm = name.split('-')
        source = registration['priors'][name]
        model = lock['models'][name]
        fit = record(f'models/{name}/fit.json')
        require(model['fit'] == inputs.add(root/f'models/{name}/fit.json') and
                model['prior'] == source['sha256'] == inputs.add(root/f'models/{name}/prior.pt') and
                source['path'] == key(r6.prior_path(int(seed), arm)) and
                source['sha256'] == registration['inputs'][source['path']] and fit['prior'] == source and
                (fit['seed'], fit['arm'], fit['train_rows_sha256'], fit['source_type_first_day']) ==
                (int(seed), arm, lock['train_rows'], True), 'Calibration is not paired with its registered prior')
    return lock


def development(inputs, root, record, registration):
    model_lock(inputs, root, record, 'validation', (17,), None, registration)
    controls = controls_for(record, 'validation', registration)
    lock = record('gamma-lock.json')
    fit_digest = inputs.add(root/'validation-lock.json')
    require(lock['fit_lock_sha256'] == fit_digest, 'Seed 17 selection refers to a different fit')
    options, receipts, details, means = {}, {}, {}, {}
    for g in r6.GAMMAS:
        pair = options[g] = {}
        summary = details[str(g)] = {}
        for arm in BRANCHES:
            name = f'17-{arm}'
            rel = f'validation/{name}/gamma-{g:g}/metrics.json'
            rec = pair[arm] = record(rel)
            receipts[str((name, g))] = inputs.add(root/rel)
            m = rec['metrics']
            require((rec['seed'], rec['arm'], rec['gamma'], rec['model_lock_sha256'], rec['controls_sha256']) ==
                    (17, arm, g, fit_digest, inputs.add(root/'validation/controls.json')) and
                    np.isfinite([m['variance_ratio'], m['sw']]).all() and m['sw'] >= 0, 'Invalid seed 17 receipt')
            flags = expression_checks(rec['expression'], controls)
            summary[arm] = dict(variance=.85 <= m['variance_ratio'] <= 1.15, expression=flags, sw=m['sw'])
        means[str(g)] = sum(v['metrics']['sw'] for v in pair.values())/len(BRANCHES)
    gamma = r6.choose(options)
    require(gamma in r6.GAMMAS and gamma == lock['gamma'] and receipts == lock['receipts']
            and details == lock['development'] and means == lock['mean_sw'], 'Development gamma selection mismatch')
    return gamma


def formal_checks(rec, old, fit, controls, summary):
    m, expr, coord = rec['metrics'], rec['expression'], rec['particles']
    cos = m['cosines']
    require(set(cos) == set(r6.TYPES) and np.isfinite(list(cos.values())).all() and
            m['min_cosine'] == min(cos.values()) and max(cos.values()) <= 1.000001,
            'Expected the original eleven coarse classes and minimum cosine')
    checks = dict(variance=.85 <= m['variance_ratio'] <= 1.15, classes=True,
                  sw=np.isfinite(m['copy_sw']).item() and 0 <= m['sw'] < m['copy_sw'],
                  worst_cosine=m['min_cosine'] >= .5)
    require(m['checks'] == checks, 'Formal latent values disagree with checks')
    stats = fit['stats']
    drift = np.linalg.norm(stats['r0'])
    require(np.isfinite([drift, stats['alpha'], *stats['w']]).all() and .9 <= stats['alpha'] <= 1.1 and
            np.isclose(drift, stats['r0_norm'], rtol=1e-12, atol=1e-15) and
            np.sum(stats['w']) == stats['sum_w'], 'Invalid calibration statistics')
    nondegenerate = stats['r0_norm'] > 1e-4 or stats['sum_w'] > 0 or abs(stats['alpha']-1) > 1e-4
    inc = rec['increment']
    orig = old['metrics']
    require(old['expression']['null_expression_and_ancestry_bit_exact'] is True and
            expr['ancestry_sha256'] == old['expression']['ancestry_sha256'] and
            coord['weights_sha256'] == old['particles']['weights_sha256'] and
            m['copy_sw'] == orig['copy_sw'] and
            inc['delta_sw'] == m['sw'] - orig['sw'] and
            inc['delta_min_cosine'] == m['min_cosine'] - orig['min_cosine'] and
            inc['variance_convergence'] == abs(orig['variance_ratio']-1) - abs(m['variance_ratio']-1) and
            inc['delta_expression'] == {k: v-old['expression']['scores'][k] for k, v in expr['scores'].items()},
            'Prior or paired increment evidence differs')
    changed = coord['changed_rows'] > 0 and coord['max_abs_delta'] > 0 and coord['delta_rms'] > 0 and (
        coord['z_sha256'] != old['particles']['z_sha256'])
    require(fit['nondegenerate'] is nondegenerate and inc['nondegenerate'] is nondegenerate and
            inc['actual_change'] is changed, 'Calibrated coordinates or parameters are unchanged')
    checks.update(expression_checks(expr, controls), nondegenerate=nondegenerate, actual_change=changed)
    require(all(checks.values()) and summary == dict(checks=checks, diagnostic_3A=m['diagnostic_3A'],
                                                      increment=inc), 'Formal Route6 gates failed')


def passed_decision(inputs, root):
    decision = inputs.json(root/'decision.json')
    require(decision['status'] == 'early_passed' and decision['failed'] == [] and decision['future_data_opened'] == []
            and decision['formal_seeds'] == list(TRAINS), 'Route6 lacks a successful six-branch early decision')
    inputs.add(root/'decision.json', DECISION)
    return decision


def qualification(inputs, root, early, models, decoder, *, decision=None):
    if decision is None:
        decision = passed_decision(inputs, root)
    artifacts = decision['artifacts_sha256']
    for name, digest in artifacts.items():
        path = root/name
        require(not Path(name).is_absolute() and path.resolve().is_relative_to(root.resolve()),
                'Early artifact outside Route6 release')
        inputs.add(path, digest)

    def record(name):
        return inputs.json(root/name, artifacts[name])

    reg = verify_registration(inputs, root, decoder)
    require(record('split.json') == early, 'Wrong Route6 early split')
    verify_rows(root, artifacts, record)
    gamma = development(inputs, root, record, reg)
    lock = model_lock(inputs, root, record, 'stage0', TRAINS, gamma, reg)
    lock_digest = inputs.add(root/'stage0-lock.json')
    handoff = record('handoff.json')
    require((handoff['lock_sha256'], handoff['gamma'], handoff['seeds'], handoff['branches'], handoff['decoder_id'],
             handoff['loader']) == (lock_digest, gamma, list(TRAINS), list(BRANCHES), decoder,
             'embryo_dynamics.route6_run.qualified_branch(train_seed, arm)') and gamma == decision['gamma'],
            'Wrong formal Route6 handoff')
    controls = controls_for(record, 'stage0', reg)
    final = record('formal-results.json')
    require(set(final) == set(lock['models']), 'Incomplete six-branch formal summary')
    for name, model in lock['models'].items():
        seed, arm = name.split('-')
        rel = f'stage0/{name}'
        fit = record(f'models/{name}/fit.json')
        rec = record(f'{rel}/gamma-{gamma:g}/metrics.json')
        old = record(f'{rel}/prior/metrics.json')
        require(model['prior'] == models[f'formal-{name}.pt'] and
                (rec['seed'], rec['arm'], rec['gamma'], rec['model_lock_sha256'], rec['controls_sha256']) ==
                (int(seed), arm, gamma, lock_digest, inputs.add(root/'stage0/controls.json')),
                'Wrong formal seed, calibration or controls')
        if arm == 'growth':
            archived = inputs.json(SHARED_TASK1.parent/'task1'/f'formal-{name}.json')
            expr = old['expression']
            require(archived['checkpoint_sha256'] == model['prior'] and
                    archived['source_indices_sha256'] == expr['ancestry_sha256'],
                    'Original CP10K validation prior or ancestry differs')
            for field in ('scores', 'css_controls'):
                np.testing.assert_allclose([expr[field][k] for k in archived[field]],
                                           list(archived[field].values()), rtol=1e-6, atol=1e-7)
        for side, evidence in [('prior', old), (f'gamma-{gamma:g}', rec)]:
            for file in ('expression.npz', 'ancestry.npz', 'particles.npz'):
                require(f'{rel}/{side}/{file}' in artifacts, 'Missing sealed early arrays')
            with np.load(root/f'{rel}/{side}/particles.npz', allow_pickle=False) as particles:
                require(array_hash(particles['z']) == evidence['particles']['z_sha256'] and
                        array_hash(particles['weight']) == evidence['particles']['weights_sha256'],
                        'Early raw particles differ from their receipt')
        formal_checks(rec, old, fit, controls, final[name])
    return dict(gamma=gamma, fits={k:v['fit'] for k,v in lock['models'].items()},
                registration_sha256=REGISTRATION, decision_sha256=inputs.add(root/'decision.json'),
                gamma_lock_sha256=inputs.add(root/'gamma-lock.json'), formal_lock_sha256=lock_digest)
