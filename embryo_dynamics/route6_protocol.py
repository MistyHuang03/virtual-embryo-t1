"""Immutable registration, input provenance, and gate definitions for 3B-EBC."""
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE/'runs/v0.8.7-route6-calibration'
OLD = CODE/'runs/astra-stage3-01'
STAGE0 = CODE/'runs/v0.8.1-stage0-diag-r3'
STAGES = ('E8.5', 'E9.5')
ARMS = ('zero', 'growth')
SEEDS = (31, 53, 79)
GAMMAS = (1., .5)
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
SW3A = dict(zero=.5237, growth=.4731)
COS3A = dict(zero=.6550, growth=.6602)
TYPES = ['AVC-CM','Blood','Foregut','IFT-CM','OFT/RV-CM','Pericardium','SV-CM','Surface Ectoderm',
         'Ventricular_CM','aSHF','pSHF']
RULES = dict(
    family='3B-EBC', prior='Historical 3B, selected source-type inference for day one, physical day 1, undamped',
    fit='Independent closed form per seed and branch on E8.5 train prior outputs and E9.5 train raw observations; unweighted source labels, ordered complete rows. CPU float64.',
    pooled='C+ only m,n>=2; p,q=trace(unbiased class covariance)/d; e=mn/(m+n); r0=sum(e*r)/sum(e)',
    shrink='sigma2=sum[(m-1)p+(n-1)q]/sum(m+n-2); tau2=max(0,(sum(e*||r-r0||^2)/d-(K-1)*sigma2)/(sum(e)-sum(e^2)/sum(e))); tau2=0 for one class',
    correction='w=e*tau2/(e*tau2+sigma2); delta=r0+w*(r-r0); alpha=clip(sqrt(sum(e*q)/sum(e*p)),.9,1.1); output class center of current F predictions + gamma*delta + alpha**gamma times centered F. Preserve prior weights and row order.',
    edge='Small/unseen classes use global drift and scale. Zero shrink denominator gives w=0. Empty C+ undefined. Both variance sums zero give neutral scale; only source variance zero gives upper clip.',
    selection='17 only, validation rows at both stages; eligible gamma requires both branches in closed variance band and all six expression checks. Minimize arithmetic mean of branch SW; if relative gap (higher-lower)/lower <.01 choose .5. Neither eligible: stop before any formal fit or evaluation.',
    formal='Lock gamma then fit all 31,53,79 x zero,growth without callbacks, lock all six before scoring any on original stage0 ordered validation+test. Report all six as one decision.',
    latent='raw weighted trace variance / E9.5 unweighted population trace in [.85,1.15]; stage3 128 directions seed 0, SW strictly below copy; eleven specified shared-class cosines, minimum >=.5',
    expression='stage3 coupled hurdle, source and endpoint paired by ancestry, CP10K, output and predict seed 17 (spawn 2 for expression), score seed 0; DES>Dcopy, DCS>Dcopy, MMD2<Mcopy, CSS<=.9*C and <=.9*C_residual, |nonzero-truth|<=.02',
    diagnostics=dict(blood_min=.8,sw_max=SW3A,worst_cosine_min=COS3A,formal_types=TYPES,
                     scope='3A benchmark comparisons and Blood are descriptive only; validation cosines reflect measurable classes only'),
    increment='Nondegenerate if norm(r0)>1e-4 or sum(w)>0 or |alpha-1|>1e-4; verify actual coordinate changes, exact null correction vs corresponding legacy F including ancestry and CSR. Report paired new-minus-prior SW, worst cosine, expression and |prior variance ratio-1|-|new ratio-1|.',
    attribution='Each calibrated branch bundles byte-identical prior and training parameter hash; no swaps. CP10K is the expression baseline for the same uncalibrated particles; no independent CP10K latent metric.',
    downstream='Only if all pass, hand off source-only inference and stage5.streams contract (output seeds 17,29,43). Coordinator handles future seals, B*, eval23 and scoring. No future target access in this run.',
    input_reuse='Every matrix originates in load_early verified against stage0 and latent export; reuse only in memory within exact ordered split, decoder and same raw input hashes. Recompute C and C_residual per forecast. No historical controls cache.')
FIXED = {
    OLD/'release/manifest.json':'fd110eb71c5dcf8e3f51324a620761304a34743028af08816061eb24b34e2a8c',
    OLD/'3B-choice.json':'2e016290ee1d73ffc4ab7f0e13ffbc169590bbee07c6eab7235cf52e932cb027',
    STAGE0/'manifest.json':'c9dd1495e57406070cd0f87716730c389e26a0b34ae41f1fafaeeadfdd593c7e',
    STAGE0/'E8.5_holdout_rows.npy':'964c6ffb815a10c9a78d7c31139fa223a4709977993a341f79dae85041426ada',
    STAGE0/'E9.5_holdout_rows.npy':'4cd310711cbfdd883aba14bf483750403bbfbeea6c235e397c6fda1d17bbb9ae'}
def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Fingerprint mismatch: {path}')
    return expected


def save(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp)/'record'
        staged.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        os.link(staged, path)


def prior_path(seed, arm):
    if arm not in ARMS or seed not in (17,*SEEDS):
        raise ValueError('Unknown prior')
    if seed == 17:
        return OLD/'paired-lr4'/arm/'dynamics.pt'
    return OLD/'release'/f'formal-{seed}-{arm}.pt'


def data_files():
    return [CODE/'data/latents/manifest.json', *(p for n in STAGES for p in
           (CODE/f'data/{n}_RNA.h5ad', CODE/f'data/latents/{n}_latents.npz'))]


def isolate():
    for key in THREADS:
        os.environ[key] = '1'
    allowed = {*FIXED, *data_files(), STAGE0/'early_diagnostics.json',
               *(prior_path(s,a) for s in (17,*SEEDS) for a in ARMS)}
    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0]))
        if not path.is_absolute() or path.is_relative_to(CODE):
            path = path.resolve()
            if ((path.is_relative_to(CODE/'runs') or path.is_relative_to(CODE/'data')) and
                    not path.is_relative_to(ROOT) and path not in allowed):
                raise PermissionError(f'Outside registered inputs: {path}')
    sys.addaudithook(audit)


def sources():
    files = [*sorted((CODE/'embryo_dynamics').rglob('*.py')),
             *sorted((CODE/'tests').glob('test_route6*.py')),
             CODE/'encoder_decoder_v1/encoder_decoder.py', CODE/'encoder_decoder_v1/__init__.py']
    return {str(p.relative_to(CODE)):sha(p) for p in files}


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    needed = {p:verify(p,h) for p,h in FIXED.items()}
    manifest = read(OLD/'release/manifest.json')
    choice = read(OLD/'3B-choice.json')
    if (choice['selected']['group'], choice['selected']['mode'], choice['training_seeds']) != (
            'paired-lr4','source',list(SEEDS)):
        raise ValueError('Different historical 3B construction')
    origins = {}
    for s in (17,*SEEDS):
        for arm in ARMS:
            p = prior_path(s,arm)
            if s == 17:
                h = choice[arm+'_sha256']
            else:
                item, = [v for v in manifest['models'] if v['file'] == p.name]
                if not item['early_latent_exact'] or item['source'] != f'formal-{s}/{arm}/dynamics.pt':
                    raise ValueError('Invalid branch release')
                h = item['sha256']
            needed[p] = verify(p,h)
            origins[f'{s}-{arm}'] = dict(path=str(p.relative_to(CODE)), sha256=h)
    hist = read(STAGE0/'manifest.json')
    for n in STAGES:
        rec = hist['inputs'][n]
        for field in ('latents','expression'):
            p = Path(rec[field])
            if p not in data_files():
                raise ValueError('Unexpected stage0 archive path')
            needed[p] = verify(p,rec[field+'_sha256'])
    extras = [data_files()[0], STAGE0/'early_diagnostics.json',
              *(CODE/'encoder_decoder_v1/model'/s for s in ('model.npz','metadata.json','selected_genes.txt','output_genes.txt'))]
    needed.update({p:sha(p) for p in extras})
    ROOT.mkdir()
    path = ROOT/'registration.json'
    save(path, dict(registered_utc=datetime.now(timezone.utc).isoformat(),rules=RULES, priors=origins, inputs={str(p.relative_to(CODE)):h for p,h in needed.items()},
                    code=sources(), decoder_id=hist['decoder_id'], python=sys.executable, threads={k:os.environ[k] for k in THREADS}))
    (ROOT/'registration.sha256').write_text(sha(path)+'  registration.json\n')
    print('Registered',sha(path),flush=True)


def registration():
    path = ROOT/'registration.json'
    verify(path,(ROOT/'registration.sha256').read_text().split()[0])
    p = read(path)
    if p['code'] != sources() or p['rules'] != RULES:
        raise ValueError('Implementation changed since registration')
    return p


def choose(options):
    eligible = {g:sum(v['metrics']['sw'] for v in pair.values())/len(ARMS)
                for g,pair in options.items() if set(pair)==set(ARMS) and all(
                    .85 <= v['metrics']['variance_ratio'] <= 1.15 and v['expression']['passed']
                    for v in pair.values())}
    if not eligible:
        return None
    if len(eligible)==2 and max(eligible.values())-min(eligible.values()) < .01*min(eligible.values()):
        return .5
    return min(eligible,key=eligible.get)
