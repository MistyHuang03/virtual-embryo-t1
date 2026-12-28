"""Cross-check a miniature Route6 decision, including split, parameter and receipt chains."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from embryo_dynamics import route6_protocol as r6
from embryo_dynamics import stage5_ebc_qualification as admission, stage5_v087_protocol as shared
from embryo_dynamics.real_t1 import checksum, write_json
from embryo_dynamics.stage4 import read
from embryo_dynamics.stage5_v087_predictions import array_hash
from tests.test_stage5_ebc_protocol import expression


class CompleteQualification(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        code = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        root = self.root = code/'early'
        root.mkdir()
        old = code/'priors'
        stage0 = code/'stage0'
        task1 = code/'task1-check'/'task1-verification.json'
        for module, name, value in [(admission,'CODE',code), (shared,'CODE',code), (r6,'OLD',old),
                                    (r6,'STAGE0',stage0), (admission,'SHARED_TASK1',task1)]:
            stack.enter_context(patch.object(module, name, value))
        def put(path, obj):
            path.parent.mkdir(parents=True,exist_ok=True)
            write_json(path,obj)
            return checksum(path)
        def save(path, **arrays):
            path.parent.mkdir(parents=True,exist_ok=True)
            np.savez(path,**arrays)
            return checksum(path)

        self.reg = dict(decoder_id='fixture', inputs={'encoder_decoder_v1/model/output_genes.txt':'panel'}, priors={})
        self.models = {}
        self.early = {}
        splits = ('validation','stage0')
        control_sha = {}
        controls = {s:dict(decoder='fixture',output_genes_sha256='panel',predict_seed=17,
                   output_seed=17,score_seed=0,target_sum=10000.,positive_mode='sample',batch_size=64,
                   inputs={},truth_rate=.1,copy=dict(de_score=0.,de_direction=.1,mmd_u=.1)) for s in splits}
        training = {}
        for stage in r6.STAGES:
            z = np.arange(120).reshape(4,30).astype(float)
            barcodes,types = np.array(list('abcd')),np.array(list('AABB'))
            split = np.array(['train','validation','train','test'])
            archive = f'data/latents/{stage}_latents.npz'
            d = save(code/archive,Z=z,split=split,barcodes=barcodes,celltype_coarse=types)
            self.reg['inputs'][archive] = d
            self.reg['inputs'][f'data/{stage}_RNA.h5ad'] = stage
            train = np.array([0,2])
            training.update({stage+'_rows':train, stage+'_barcodes':barcodes[train],stage+'_types':types[train]})
            for name in splits:
                idx = np.array([1]) if name=='validation' else np.array([1,3])
                save(root/name/(stage+'-rows.npz'),rows=idx,z=z[idx],barcodes=barcodes[idx],
                     types=types[idx],split=split[idx])
                controls[name]['inputs'][stage] = dict(expression_sha256=stage,latents_sha256=d,
                        rows_sha256=array_hash(idx), barcodes_sha256=array_hash(barcodes[idx]))
            stage0.mkdir(exist_ok=True)
            np.save(stage0/f'{stage}_holdout_rows.npy',idx)
            self.early[stage] = dict(n_train=2,n_holdout=2,latents_sha256=d,
                                     holdout_sha256=checksum(stage0/f'{stage}_holdout_rows.npy'))
        for s in splits:
            control_sha[s] = put(root/s/'controls.json', controls[s])
        train_hash = save(root/'train-rows.npz', **training)
        put(root/'split.json',self.early)
        receipts, dev, means, final = {}, {}, {}, {}
        selection = None
        for split, seeds, gammas in [('validation',(17,),r6.GAMMAS),('stage0',r6.SEEDS,(.5,))]:
            models = {}
            for seed in seeds:
                for arm in r6.ARMS:
                    name = f'{seed}-{arm}'
                    p = r6.prior_path(seed,arm)
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_bytes(name.encode())
                    self.models[p.name] = digest = checksum(p)
                    path = shared.key(p)
                    self.reg['inputs'][path] = digest
                    self.reg['priors'][name] = dict(path=path,sha256=digest)
                    folder = root/'models'/name
                    h = put(folder/'fit.json',dict(seed=seed,arm=arm,source_type_first_day=True,
                            prior=self.reg['priors'][name],train_rows_sha256=train_hash,
                            stats=dict(r0=[.1],r0_norm=.1,alpha=1.,w=[0.],sum_w=0.),nondegenerate=True))
                    (folder/'prior.pt').write_bytes(p.read_bytes())
                    models[name] = dict(fit=h,prior=digest)
            lock = put(root/(split+'-lock.json'), dict(registration=admission.REGISTRATION,train_rows=train_hash,
                       models=models,gammas=list(gammas),selection_sha256=selection))
            for g in gammas:
                for name in models:
                    t,arm = name.split('-')
                    SW = .5
                    flags=dict(variance=True,sw=True,classes=True,worst_cosine=True)
                    m=dict(sw=SW,copy_sw=.7,cosines=dict.fromkeys(r6.TYPES,.5),min_cosine=.5,
                           variance_ratio=1.,checks=flags,diagnostic_3A=dict(blood_ge_080=False))
                    expr=expression()
                    metrics=dict(seed=int(t),arm=arm,gamma=g,metrics=m,expression=expr,
                                 model_lock_sha256=lock,controls_sha256=control_sha[split])
                    folder=root/split/name
                    trial=folder/f'gamma-{g:g}'
                    if split=='validation':
                        h=put(trial/'metrics.json',metrics)
                        receipts[str((name,g))]=h
                        dev.setdefault(str(g),{})[arm]=dict(variance=True,expression=expr['checks'],sw=SW)
                        means[str(g)] = SW
                        continue
                    inc=dict(delta_sw=0.,delta_min_cosine=0.,variance_convergence=0.,
                             delta_expression=dict.fromkeys(expr['scores'],0.),nondegenerate=True,actual_change=True)
                    orig=dict(metrics=m,expression=dict(expr,null_expression_and_ancestry_bit_exact=True))
                    for part,entry,v in [(folder/'prior',orig,0.),(trial,metrics,1.)]:
                        z=np.full((2,30),v)
                        w=np.array([.5,.5])
                        entry['particles']=dict(z_sha256=array_hash(z),weights_sha256=array_hash(w),
                                                changed_rows=2 if v else 0,max_abs_delta=v,delta_rms=v)
                        save(part/'particles.npz',z=z,weight=w)
                        save(part/'ancestry.npz',source_index=np.arange(2))
                        save(part/'expression.npz',data=np.ones(2))
                    metrics['increment']=inc
                    put(folder/'prior/metrics.json',orig)
                    put(trial/'metrics.json',metrics)
                    final[name]=dict(checks=dict(flags,**expr['checks'],nondegenerate=True,actual_change=True),
                                     diagnostic_3A=m['diagnostic_3A'],increment=inc)
                    if arm == 'growth':
                        put(task1.parent/'task1'/f'formal-{name}.json',
                            dict(checkpoint_sha256=models[name]['prior'],source_indices_sha256=expr['ancestry_sha256'],
                                 css_controls=expr['css_controls'],scores=expr['scores']))
            if split=='validation':
                selection=put(root/'gamma-lock.json',dict(gamma=.5,receipts=receipts,development=dev,mean_sw=means,
                                                        fit_lock_sha256=lock))
        put(root/'formal-results.json',final)
        put(root/'handoff.json',dict(lock_sha256=lock,gamma=.5,seeds=list(r6.SEEDS),branches=list(r6.ARMS),
                                     decoder_id='fixture',loader='embryo_dynamics.route6_run.qualified_branch(train_seed, arm)'))
        self.decision = dict(status='early_passed',failed=[],gamma=.5,formal_seeds=list(r6.SEEDS),future_data_opened=[])
        self.seal()
        stack.enter_context(patch.object(admission,'verify_registration',return_value=self.reg))

    def seal(self):
        files = {str(p.relative_to(self.root)):checksum(p) for p in self.root.rglob('*')
                 if p.is_file() and p.name != 'decision.json'}
        write_json(self.root/'decision.json',dict(self.decision,artifacts_sha256=files))

    def verify(self):
        with patch.object(admission, 'DECISION', checksum(self.root/'decision.json')):
            return admission.qualification(shared.Inputs(),self.root,self.early,self.models,'fixture')

    def test_six_real_schema_branches_and_checks_against_stale_or_rebound_artifacts(self):
        result = self.verify()
        self.assertEqual(len(result['fits']),6)
        self.assertEqual(result['gamma'],.5)
        for rel,key,value in [('formal-results.json','53-growth',None), ('gamma-lock.json','gamma',1.),
                              ('models/79-zero/fit.json','seed',31),
                              ('stage0/53-zero/gamma-0.5/metrics.json','controls_sha256','foreign'),
                              ('stage0/31-growth/prior/metrics.json','particles',{}),
                              ('stage0-lock.json','selection_sha256','foreign')]:
            p=self.root/rel
            before=p.read_bytes()
            data=read(p)
            if value is None:
                del data[key]
            else:
                data[key]=value
            write_json(p,data)
            with self.subTest(file=rel), self.assertRaisesRegex(ValueError,'Checksum'):
                self.verify()
            self.seal()
            with self.subTest(rebound=rel), self.assertRaises((ValueError, KeyError)):
                self.verify()
            p.write_bytes(before)
            self.seal()
        with np.load(self.root/'train-rows.npz') as data:
            arrays = dict(data)
        arrays['E8.5_rows'] = np.array([1,3])
        np.savez(self.root/'train-rows.npz',**arrays)
        self.seal()
        with self.assertRaises(AssertionError):
            self.verify()
