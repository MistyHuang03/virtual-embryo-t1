import unittest
from copy import deepcopy

import numpy as np

from embryo_dynamics.metrics.t1 import aggregate
from embryo_dynamics.stage5 import jobs, streams
from embryo_dynamics.stage5_selection import METRICS, choose, judge, summarize


def summary(des, dcs, mmd, css, total):
    raw = dict(zip((*METRICS,'score'),(des,dcs,mmd,css,total)))
    return dict(overall=raw,batches={f'eval{i}':dict(mean=raw.copy()) for i in (1,2,3)})


class Stage5ProtocolTests(unittest.TestCase):
    def test_seed_grid_and_independent_paired_streams(self):
        plan = jobs()
        self.assertEqual(len(plan),40)
        self.assertEqual(len({j['id'] for j in plan}),40)
        by_id = {j['id']:j for j in plan}
        self.assertEqual(sum(j['train_seed'] is not None for j in plan),18)
        for t in (31,53,79):
            for seed in (17,29,43):
                paired = [streams(by_id[f'Route2-B-{g}-t{t}-s{seed}']) for g in ('zero','growth')]
                self.assertEqual(paired[0][0],paired[1][0])
                children = np.random.SeedSequence(seed).spawn(3)
                self.assertEqual(paired[0][0],int(children[0].generate_state(1,dtype='uint64')[0]))
                for i in (1,2):
                    value = paired[0][i].random(4)
                    np.testing.assert_array_equal(value,paired[1][i].random(4))
                    np.testing.assert_array_equal(value,np.random.default_rng(children[i]).random(4))

    def test_composite_absolute_inclusive_relative_strict(self):
        bases = dict(copy_last=summary(0,0,.1,.004,50),pseudobulk_shift=summary(-.08,.12,.07,.009,48))
        cand = summary(-.05,.11,.08,.0065,51)
        self.assertTrue(judge(cand,bases)['composite'])
        self.assertFalse(judge(cand,bases)['strict'])
        cand['overall']['score'] = 50
        self.assertFalse(judge(cand,bases)['composite'])
        cand['overall']['score'] = 51
        cand['overall']['variogram'] = .0065001
        self.assertFalse(judge(cand,bases)['composite'])
        cand['overall']['variogram'] = .0065
        bases['pseudobulk_shift']['overall']['de_score'] = -.05
        self.assertFalse(judge(cand,bases)['composite'])

    def test_strict_requires_every_batch_and_includes_exact_ties(self):
        base = summary(0,.1,.06,.005,50)
        candidate = deepcopy(base)
        result = judge(candidate,{'copy_last':base,'pseudobulk_shift':base})
        self.assertTrue(result['strict'])
        candidate['batches']['eval3']['mean']['mmd_u'] += .00001
        result = judge(candidate,{'copy_last':base,'pseudobulk_shift':base})
        self.assertEqual(result['strict_batches'],{'eval1':True,'eval2':True,'eval3':False})
        self.assertFalse(result['strict'])

    def test_selection_margins_and_tied_mmd(self):
        a,b,c = 'Route2-A-zero','Route2-B-zero','Route3-zero'
        groups = {name:summary(0,0,.07,0,s) for name,s in ((a,55.375),(b,55),(c,55.875))}
        self.assertEqual(choose(groups,groups)['selected'],b)
        groups[c]['overall']['score'] = 56
        self.assertEqual(choose(groups,groups)['selected'],c)
        groups[a]['overall']['score'] = 55.5
        self.assertEqual(choose(groups,groups)['selected'],a)
        groups['Route3-growth'] = summary(0,0,.05,0,56)
        self.assertEqual(choose(groups,groups)['route3'],'Route3-growth')
        self.assertIsNone(choose(groups,[])['selected'])

    def test_aggregate_each_forecast_before_averaging_and_require_complete_grid(self):
        plan = [dict(id=k,arm=k) for k in ('copy_last','pseudobulk_shift')]
        plan.extend(dict(id='r'+str(i),arm='Route3-zero') for i in (1,2))
        anchor = {k:(1.,0.) if k in ('mmd_u','variogram') else (0.,1.) for k in METRICS}
        rows = []
        for batch in ('eval1','eval2','eval3'):
            for j in plan:
                raw = {k:(right if j['id']=='r2' else left) for k,(left,right) in anchor.items()}
                rows.append(dict(batch=batch,**j,**raw,score=aggregate(raw,anchor)['score']))
        result = summarize(rows,plan)
        self.assertEqual(result['groups']['Route3-zero']['overall']['score'],75)
        with self.assertRaises(ValueError):
            summarize(rows[:-1],plan)
        with self.assertRaises(ValueError):
            summarize([*rows[:-1],rows[0]],plan)
