import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist
import torch

from embryo_dynamics.route4_model import BoundedRate, Flow, density_prob, fit_motion, growth_target, minibatch_plans
from embryo_dynamics.route4_protocol import CODE, ROOT, STAGE0, check_path, check_seed, registration
from embryo_dynamics.route4_expression import score_pair
from embryo_dynamics.route4_score import latent_checks, ranking


class Route4Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    @unittest.skipUnless((CODE / "data/latents/E9.5_latents.npz").exists(),
                         "Private historical latent matrices required for Route 4 registration")
    def test_isolation_and_registration(self):
        p = registration()
        self.assertEqual(len({(q['alpha'],q['cycle'],q['kinetic']) for q in p['grid']}),12)
        for s in (31,53,79):
            with self.assertRaises(ValueError):
                check_seed(s)
        for path in (CODE/'data/E10.5_RNA.h5ad', CODE/'data/E12.5_RNA.h5ad',
                     CODE/'data/latents/all_latents.npz', CODE/'runs/v0.9.0-eval/score.json',
                     CODE/'runs/v0.8.7-stage3a-independent/grid.json', STAGE0/'early_diagnostics.json'):
            with self.assertRaises(PermissionError):
                check_path(path)
        check_path(CODE/'data/E8.5_RNA.h5ad')
        check_path(ROOT/'decision.json')

    def test_density_and_optimal_coupling(self):
        r = np.linspace(.2,2,100)
        p0, p1 = [density_prob(r,a,30) for a in (0.,.35)]
        self.assertTrue(np.all(p0 == .01))
        self.assertGreater(p1[-1],p1[0])
        self.assertLessEqual(p1.max()/p1.min(),4.0000001)
        x,y = torch.randn(100,2),torch.randn(100,2)
        plans = minibatch_plans((x,y),(r,r),.35,17,updates=2,size=64)
        self.assertTrue(torch.equal(plans,minibatch_plans((x,y),(r,r),.35,17,updates=2,size=64)))
        for a,b in plans:
            cost = cdist(x[a],y[b],'sqeuclidean')
            self.assertLessEqual(np.trace(cost),np.trace(cost[:,::-1]))

    def test_both_fields_train_and_spectral_bounds(self):
        x,y = torch.randn(80,4),torch.randn(85,4)+1
        r = [np.ones(len(z)) for z in (x,y)]
        plan = minibatch_plans((x,y),r,0.,17,updates=3,size=64)
        model,history = fit_motion(torch.zeros(4),torch.tensor(1.),(x,y),plan,
                                   dict(cycle=.2,kinetic=.02),17)
        self.assertTrue(np.isfinite(history).all())
        for total,fm,cycle,kinetic in history:
            self.assertGreater(cycle,0)
            self.assertGreater(kinetic,0)
            self.assertAlmostEqual(total,fm+.2*cycle+.02*kinetic,places=5)
        for field in (model.forward_field,model.reverse_field):
            self.assertGreater(float(field.skip.weight.detach().norm()),0.)
            for layer,cap in ((field.skip,1.),(field.hidden,1.5),(field.out,1.5)):
                self.assertLessEqual(float(torch.linalg.matrix_norm(layer.weight.detach(),2)),cap+2e-6)

    def test_growth_changes_only_mass_and_uses_observed_endpoint(self):
        model = Flow(torch.zeros(2),torch.tensor(1.))
        x = torch.randn(128,2)
        z,w,logm = model.forecast(x)
        self.assertTrue(torch.all(w == 1/len(x)) and torch.all(logm == 0))
        model.rate = BoundedRate(2)
        z2,w2,logm2 = model.forecast(x)
        self.assertTrue(torch.equal(z,z2))
        self.assertLessEqual(float(logm2.abs().max()),.5)
        self.assertGreater(float(w2.max()-w2.min()),0.)
        x = torch.tensor([[-2.],[-2.],[2.],[2.]])
        a,b = [growth_target(x,torch.full((4,1),y)) for y in (-2.,2.)]
        self.assertGreater(float(a[0]),float(a[-1]))
        torch.testing.assert_close(a,b.flip(0))

    @unittest.skipUnless((CODE / "data/latents/E9.5_latents.npz").exists(),
                         "Private historical latent matrices required for Route 4 registration")
    def test_expression_short_circuit_thresholds_and_tie(self):
        with patch('embryo_dynamics.route4_expression.EncoderDecoder.load',side_effect=AssertionError):
            with self.assertRaises(ValueError):
                score_pair(None,{},dict(zero=dict(passed=True),growth=dict(passed=False)))
        p = registration()
        for arm in ('zero','growth'):
            floor = p['gates']['min_cosine'][arm]
            m = dict(passed=True,variance_ratio=.85,sw=p['gates']['sw_max'][arm],copy_sw=1.,
                     cosines={**{str(i):floor for i in range(10)},'Blood':.80})
            self.assertTrue(all(latent_checks(m,arm,p['gates']).values()))
            m['cosines']['Blood'] = np.nextafter(.80,0.)
            self.assertFalse(latent_checks(m,arm,p['gates'])['blood'])
        def row(id, sw, cos, mmd):
            a = dict(metrics=dict(sw=sw),min_cosine=cos)
            b = dict(scores=dict(mmd_u=mmd))
            return dict(point=dict(id=id),passed=True,latent=dict(zero=a,growth=a),
                        expression=dict(zero=b,growth=b))
        a,b,c = row('A',.15,.85,.025),row('A',.14,.80,.02),row('C',.15,.85,.025)
        sw, neg_cos, mmd, name = ranking([a,b])
        self.assertEqual((sw, neg_cos, name), (.15, -.80, 'A'))
        self.assertAlmostEqual(mmd, .0225)
        self.assertLess(ranking([a]),ranking([c]))


if __name__ == '__main__':
    unittest.main()
