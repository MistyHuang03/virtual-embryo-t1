from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from embryo_dynamics.contracts import ParticleState, Snapshot
from embryo_dynamics.growth.estimate import GrowthFitConfig
from embryo_dynamics.growth.joint import fit_joint_growth
from embryo_dynamics.predict import predict
from embryo_dynamics.solver import simulate
from embryo_dynamics.train import FitConfig, fit, save_checkpoint, load_checkpoint
from virtual_embryo.release import ASSETS, load_model


class MovingCenterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        u = torch.tensor([[-2., 1.], [0., 2.], [1., -2.], [2., 0.]], dtype=torch.float64)
        labels = torch.tensor([0, 0, 1, 1])
        self.weights = u.new_tensor([.3, .1, .2, .4])
        self.source = Snapshot(u, labels, 0, 'test', ('a', 'b'), self.weights)
        self.last = replace(self.source, time=1, z=u + u.new_tensor([[1., 2.], [-1., 3.]])[labels])
        self.config = FitConfig(drift='type_dissipative', source_type_first_day=True,
                                dissipative_center_mode='moving', freeze_dissipative_factor=True,
                                max_step=.125, diffusion=0., dissipative_kappa=.05, readout_steps=1,
                                warmup_steps=1, joint_steps=1, batch_size=8, sinkhorn_iterations=3)
        self.model = fit((self.source,self.last), self.config)

    def test_fixed_class_centroids_follow_velocity_on_both_days_and_damped_day(self):
        model = self.model
        model.motion.skew[0,1] = .25
        for source,alpha in ((self.source,1.),(self.last,1.),(self.last,.75)):
            p=predict(model,source,[source.time+1],seed=7,extrapolate_alpha=alpha)[source.time+1]
            for k in (0,1):
                mask=source.cell_type==k
                w=self.weights[mask]/self.weights[mask].sum()
                expected=w @ source.z[mask] + alpha * model.motion.velocity[k]
                torch.testing.assert_close(w @ p.z[mask],expected,atol=1.e-10,rtol=0.)
        legacy=replace(model,config=replace(model.config,dissipative_center_mode='pooled'))
        p=predict(legacy,self.last,[2],seed=7)[2]
        self.assertGreater(float(((p.z-self.last.z-model.motion.velocity[self.last.cell_type])*
                                 self.weights[:,None]).sum(0).abs().max()),1.e-3)

    def test_ou_variance_and_moving_velocity_jacobian(self):
        m=self.model
        m.motion.skew.zero_()
        m=replace(m,config=replace(m.config,max_step=.005))
        p=predict(m,self.source,[1],seed=7)[1]
        for k in (0,1):
            mask=self.source.cell_type==k
            w=self.weights[mask]/self.weights[mask].sum()
            def var(z):
                return w @ (z-w @ z).square().sum(1)
            self.assertLess(abs(float(var(p.z[mask])/var(self.source.z[mask]))-np.exp(-.1)),1.e-3)
        m.motion.velocity.requires_grad_(True)
        init=ParticleState.from_snapshot(self.source)
        origin=m.motion.source_centers(init.z,init.weight,self.source.cell_type)
        q=torch.nn.functional.one_hot(self.source.cell_type,2).to(init.z)
        end=simulate(init,[.25,1.],m.motion.moving_field(origin,q),max_step=.125,drift_with_time=True)[1.]
        derivative=torch.autograd.grad(end.z[0,0],m.motion.velocity)[0]
        torch.testing.assert_close(derivative,init.z.new_tensor([[1.,0.],[0.,0.]]),rtol=0,atol=1.e-12)

    def test_format_six_reload_and_factor_through_both_fits(self):
        joint=fit_joint_growth(self.model,(self.source,self.last),GrowthFitConfig('type_constant',steps=2),
                               seed=17,feature_count=4)
        for m in (self.model,joint):
            self.assertEqual(torch.count_nonzero(m.motion.factor),0)
            self.assertFalse(m.motion.factor.requires_grad)
            a=m.motion.matrix()
            torch.testing.assert_close(torch.linalg.eigvalsh((a+a.T)/2),a.new_full((2,),-.05),rtol=0,atol=1.e-8)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'model.pt'
                save_checkpoint(m,path)
                self.assertEqual(torch.load(path,weights_only=True)['format'],6)
                other=load_checkpoint(path)
                self.assertEqual(m.config,other.config)
                for s in (self.source,self.last):
                    a,b=[predict(item,s,[s.time+1],seed=11)[s.time+1] for item in (m,other)]
                    for key in ('z','weight','type_probs'):
                        self.assertTrue(torch.equal(getattr(a,key),getattr(b,key)))

    @unittest.skipUnless((ASSETS / "reference.npz").exists(),
                         "Exact v1.0.0 replay needs the original cell-level reference cache")
    def test_all_six_published_checkpoints_match_prechange_reference(self):
        # Hash concatenated raw z, weight, type_probs on the released 1,706 rows, seed 17.
        goldens = {31:('e918c2ef39ba7622dbfedf5d241fc828f13a160d3f31f89b5f78abb2f487a86a',
                       '7c30f7bd48406447ec220473271d3f48fd1ca089156ec8d51943cf4976738fea'),
                   53:('82ceca6cc4d75824137eeaad65be11aab96285d6248f0cbb091914359f692a4e',
                       '350c87f90bc36f250845d321424079b97f4973af906a917403b54b799c492707'),
                   79:('7704b5fe1842165c54ef951a28232c58f98f601c68602143b37e0bb13ebc10fd',
                       '6508d59535e2c3596cc5d2e619222d5f73f130ae13eb2d18a6fd42a1ea67889b')}
        with np.load(ASSETS/'reference.npz') as data:
            for train, hashes in goldens.items():
                for arm, expected in zip(('zero','growth'),hashes):
                    m=load_model(train,arm).dynamics
                    self.assertEqual(m.config.dissipative_center_mode,'pooled')
                    labels=torch.tensor([m.type_vocab.index(t) for t in data['coarse']])
                    s=Snapshot(torch.from_numpy(data['z']).double(),labels,1,m.representation_id,m.type_vocab)
                    p=predict(m,s,[2],seed=17)[2]
                    h=sha256()
                    for value in (p.z,p.weight,p.type_probs):
                        h.update(value.contiguous().numpy().tobytes())
                    self.assertEqual(h.hexdigest(),expected)

    def test_configuration_and_missing_type_fallback(self):
        with self.assertRaises(ValueError):
            FitConfig(dissipative_center_mode='moving')
        with self.assertRaises(ValueError):
            replace(self.config,dissipative_center_mode='invalid')
        m=self.model.motion
        m.new_type[1]=True
        m.proxy[1]=m.velocity[1]
        z=self.source.z[:2]
        w=self.weights[:2]
        labels=self.source.cell_type[:2]
        for training in (True,False):
            centers=m.source_centers(z,w,labels,training=training)
            torch.testing.assert_close(centers[0],w @ z/w.sum())
            torch.testing.assert_close(centers[1],m.centers[1]-m.proxy[1] if training else m.centers[1])
