from copy import deepcopy
from io import BytesIO
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from embryo_dynamics import route6_protocol as r6
from embryo_dynamics import stage5_ebc_protocol as design, stage5_ebc_qualification as admission
from embryo_dynamics import stage5_ebc_score as results, stage5_ebc_source as source
from embryo_dynamics import stage5_v087_protocol as shared
from embryo_dynamics.real_t1 import checksum, write_json
from embryo_dynamics.stage4 import read
from embryo_dynamics.stage5 import BATCHES
from embryo_dynamics.stage5_v087_selection import B0, CP


class MatrixAndSelection(unittest.TestCase):
    def test_exact_independent_plan(self):
        plan = design.jobs(Path('/fixture'))
        self.assertEqual(len(plan), len({j['id'] for j in plan}))
        self.assertEqual((len(plan), sum(bool(j['archived']) for j in plan)), (41,14))
        expected = {(a,t,s) for a in design.ARMS.values() for t in (31,53,79) for s in (17,29,43)}
        new = [j for j in plan if j.get('calibration')]
        self.assertEqual({(j['arm'],j['train_seed'],j['seed']) for j in new}, expected)
        for j in new:
            name = j['calibration']
            self.assertEqual(Path(j['model']).name,'formal-'+name+'.pt')
            self.assertEqual(j['renormalize_target_sum'],10000.)
            self.assertIsNone(j['extrapolate_alpha'])
        self.assertEqual(len({j['arm'] for j in plan}),7)

    def test_strict_eval23_and_stable_name_after_mmd(self):
        zero, growth = design.ARMS.values()
        def group(scores, mmd):
            return dict(overall=dict(score=sum(scores)/3, mmd_u=mmd),
                        batches={b:dict(mean=dict(score=v)) for b,v in zip(BATCHES,scores)},
                        eval23=dict(score=sum(scores[1:])/2))
        groups = {B0:group([60,60,60],.05), CP:group([60,61,61],.04),
                  zero:group([59,62,62],.06), growth:group([59,62,62],.06)}
        gates = {k:dict(main=True) for k in groups}
        choice = results.select(groups,gates)
        self.assertEqual((choice['benchmark'],choice['selected']), (CP, growth))
        self.assertEqual(set(choice['finalists']),{CP,zero,growth})
        self.assertEqual(choice['differences_vs_benchmark'][growth], dict(eval1=-1,eval2=1,eval3=1,eval23=1))
        groups[zero]['overall']['mmd_u'] = .059
        self.assertEqual(results.select(groups,gates)['selected'], zero)
        groups[zero] = group([99,62,60],.001)
        gates[growth]['main'] = False
        self.assertEqual(results.select(groups,gates)['finalists'],[CP])
        groups[CP] = group([60,60,60],.001)
        self.assertEqual(results.select(groups,gates)['benchmark'],B0)
        groups[CP] = group([58,61,61],.05)
        self.assertEqual(results.select(groups,gates)['benchmark'],B0)
        groups[CP]['overall']['mmd_u'] = .04999
        self.assertEqual(results.select(groups,gates)['benchmark'],CP)
        gates[CP]['main'] = False
        groups[zero] = group([58,61,61],.05)
        self.assertEqual(results.select(groups,gates)['selected'],min(B0,zero))
        gates[B0]['main'] = False
        with self.assertRaises(ValueError):
            results.select(groups,gates)


def controls():
    return dict(copy=dict(de_score=0.,de_direction=.1,mmd_u=.1),truth_rate=.1)


def expression():
    return dict(scores=dict(de_score=.2,de_direction=.2,mmd_u=.05,variogram=.003,nonzero_fraction=.11),
                css_controls=dict(C=.01,C_residual=.02),checks={k:True for k in
                ('DES','DCS','MMD2','CSS_mean','CSS_residual','nonzero')},passed=True,
                cp10k_median=10000.,cp10k_max_error=.001,ancestry_sha256='idx')


class Admission(unittest.TestCase):
    def test_reject_stopped_decision_before_opening_other_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for status,failed,seeds in [('development_failed',['both_gamma_ineligible'],[]),
                                        ('early_failed',['53-zero.sw'],list(shared.TRAINS)),
                                        ('early_passed',[],[31,53])]:
                write_json(root/'decision.json',dict(status=status,failed=failed,formal_seeds=seeds,
                                                     future_data_opened=[]))
                with self.assertRaisesRegex(ValueError,'six-branch'):
                    admission.qualification(shared.Inputs(),root,{}, {},'fixture')

    def test_formal_values_recomputed_even_with_green_aggregate(self):
        m = dict(sw=.5,copy_sw=.7,cosines=dict.fromkeys(r6.TYPES,.5),min_cosine=.5,variance_ratio=.85,
                 checks=dict(variance=True,sw=True,classes=True,worst_cosine=True),
                 diagnostic_3A=dict(blood_ge_080=False,sw_at_most_reference=False))
        old = dict(metrics=dict(m,sw=.6,min_cosine=.4,variance_ratio=.8),
                   expression=dict(expression(),null_expression_and_ancestry_bit_exact=True),
                   particles=dict(weights_sha256='w',z_sha256='base'))
        inc = dict(delta_sw=m['sw']-.6,delta_min_cosine=m['min_cosine']-.4,
                   variance_convergence=abs(.8-1)-abs(.85-1),
                   delta_expression=dict.fromkeys(expression()['scores'],0.),nondegenerate=True,actual_change=True)
        rec = dict(metrics=m,expression=expression(),increment=inc,
                   particles=dict(weights_sha256='w',z_sha256='corrected',changed_rows=2,max_abs_delta=.1,delta_rms=.05))
        fit = dict(stats=dict(r0=[.1],r0_norm=.1,w=[0.],sum_w=0.,alpha=1.),nondegenerate=True)
        summary = dict(checks=dict(**m['checks'],**rec['expression']['checks'],nondegenerate=True,actual_change=True),
                       diagnostic_3A=m['diagnostic_3A'],increment=inc)
        admission.formal_checks(rec,old,fit,controls(),summary)
        for field, update in [
                ('metrics',dict(variance_ratio=1.151)), ('metrics',dict(sw=.7)), ('metrics',dict(min_cosine=.4)),
                ('metrics',dict(cosines={str(i):.5 for i in range(11)})),
                ('particles',dict(changed_rows=0)), ('particles',dict(weights_sha256='wrong')),
                ('expression',dict(ancestry_sha256='unpaired')), ('expression',dict(cp10k_max_error=50.)),
                ('expression',dict(scores=dict(rec['expression']['scores'], de_direction=0.)))]:
            v = deepcopy(rec)
            v[field].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                admission.formal_checks(v,old,fit,controls(),summary)
        with self.assertRaises(ValueError):
            admission.formal_checks(rec,old,dict(fit,stats=dict(fit['stats'],r0=[0],r0_norm=0)),
                                    controls(),summary)
        old['expression']['null_expression_and_ancestry_bit_exact'] = False
        with self.assertRaises(ValueError):
            admission.formal_checks(rec,old,fit,controls(),summary)

    def test_development_only_validates_the_original_two_gamma_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = lambda name: read(root/name)
            def put(rel, obj):
                p=root/rel
                p.parent.mkdir(parents=True,exist_ok=True)
                write_json(p,obj)
                return checksum(p)
            h = put('validation-lock.json',{})
            c = put('validation/controls.json', controls())
            receipts, dev, means = {},{},{}
            for g in r6.GAMMAS:
                sw = .501 if g == .5 else .5
                means[str(g)] = sw
                dev[str(g)] = {}
                for arm in shared.BRANCHES:
                    name = f'17-{arm}'
                    m = dict(sw=sw,variance_ratio=1.)
                    e = expression()
                    dev[str(g)][arm] = dict(variance=True,expression=e['checks'],sw=sw)
                    rec = dict(seed=17,arm=arm,gamma=g,metrics=m,expression=e,model_lock_sha256=h,controls_sha256=c)
                    receipts[str((name,g))] = put(f'validation/{name}/gamma-{g:g}/metrics.json',rec)
            lock = dict(gamma=.5, mean_sw=means,development=dev,receipts=receipts,fit_lock_sha256=h)
            put('gamma-lock.json',lock)
            def check():
                return admission.development(shared.Inputs(),root,log,{})
            with patch.object(admission,'model_lock'), patch.object(admission,'controls_for',return_value=controls()):
                self.assertEqual(check(),.5)
                for bad in (dict(lock,gamma=1.),dict(lock,receipts={}),dict(lock,fit_lock_sha256='other')):
                    put('gamma-lock.json',bad)
                    with self.assertRaises(ValueError):
                        check()
                put('gamma-lock.json',lock)
                path='validation/17-growth/gamma-1/metrics.json'
                put(path,dict(log(path),seed=31))
                with self.assertRaises(ValueError):
                    check()


class RegisteredSources(unittest.TestCase):
    def test_archived_public_loader_uses_original_tree_and_seal_survives_loss_of_handoff(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            root,early=base/'eval',base/'early'
            root.mkdir()
            early.mkdir()
            files={'embryo_dynamics/__init__.py':b'',
                   'embryo_dynamics/route6_run.py': b'from pathlib import Path\n'
                   b'def qualified_branch(train_seed, arm):\n'
                   b'    p = Path(__file__).resolve().parents[1]/"runs/v0.8.7-route6-calibration/registration.json"\n'
                   b'    return train_seed, arm, p.exists()\n'}
            hashes={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
            write_json(early/'registration.json',dict(code=hashes))
            def archive(path, include):
                with tarfile.open(path,'w:gz') as tar:
                    for name,data in include.items():
                        info=tarfile.TarInfo(name)
                        info.size=len(data)
                        tar.addfile(info,BytesIO(data))
            handoff=early/source.ARCHIVE
            with patch.object(source,'REGISTRATION',checksum(early/'registration.json')):
                for bad in ({},dict(files,**{'../other':b'bad'}),dict(files,**{'embryo_dynamics/__init__.py':b'bad'})):
                    archive(handoff,bad)
                    with self.assertRaises(ValueError):
                        source.snapshot(root,early,create=True)
                    self.assertFalse((root/source.ARCHIVE).exists())
                archive(handoff,files)
                digest=source.snapshot(root,early,create=True)
                handoff.unlink()
                with source.registered_loader(root,early,digest) as loader:
                    self.assertEqual(loader(31,'growth'),(31,'growth',True))
                self.assertEqual(source.snapshot(root,early),digest)
