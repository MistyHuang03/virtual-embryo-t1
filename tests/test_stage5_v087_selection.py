import copy
import unittest
from pathlib import Path

import numpy as np

from embryo_dynamics.stage5 import streams
from embryo_dynamics.stage5_v087_protocol import EARLY, OUTPUTS, TRAINS, jobs
from embryo_dynamics.stage5_v087_selection import B0, CP, PUBLISHED, REFERENCE, gates, selection, split, summarize


def summary(score=54., de=-.15, dcs=.11, mmd=.080, css=.0055):
    raw = dict(score=score, de_score=de, de_direction=dcs, mmd_u=mmd, variogram=css)
    return split([dict(batch=b, **raw) for b in ('eval1', 'eval2', 'eval3')])


def baselines():
    return dict(copy_last=summary(50., 0, 0, .08798, .005726),
                pseudobulk_shift=summary(47.76, -.232, .1011, .08082, .008888))


class Stage5V087SelectionTests(unittest.TestCase):
    def test_exact_matrix_archives_models_and_rng(self):
        plan = jobs()
        self.assertEqual(len(plan), len({j['id'] for j in plan}))
        self.assertEqual((len(plan), len({j['arm'] for j in plan}), sum(bool(j['archived']) for j in plan)),
                         (59, 9, 14))
        alternate = jobs(Path('/approved/early'))
        self.assertEqual([j['id'] for j in alternate], [j['id'] for j in plan])
        for j in alternate:
            iso = j['arm'].startswith('Route2-B-iso')
            if iso:
                self.assertIn('approved/early/release/formal-', j['model'])
            if j['archived'] is None:
                self.assertEqual(j['renormalize_target_sum'], 10000.)
        by_id = {j['id']: j for j in plan}
        for t in TRAINS:
            for s in OUTPUTS:
                old, cp = (by_id[f'{a}-t{t}-s{s}'] for a in (B0, CP))
                self.assertEqual(old['model'], cp['model'])
                self.assertEqual(old['extrapolate_alpha'], cp['extrapolate_alpha'])
                for arm, alpha in [('zero-a075', .75), ('growth-a100', 1.)]:
                    j = by_id[f'Route2-B-iso-{arm}-t{t}-s{s}']
                    self.assertIn(f'{EARLY.name}/release/formal-{t}/{arm.split("-")[0]}/dynamics.pt', j['model'])
                    self.assertEqual(j['extrapolate_alpha'], alpha)
                old_s, cp_s = streams(old), streams(cp)
                children = np.random.SeedSequence(s).spawn(3)
                self.assertEqual(old_s[0], cp_s[0])
                self.assertEqual(cp_s[0], int(children[0].generate_state(1, dtype='uint64')[0]))
                for i in [1, 2]:
                    sample = old_s[i].random(8)
                    np.testing.assert_array_equal(cp_s[i].random(8), sample)
                    np.testing.assert_array_equal(np.random.default_rng(children[i]).random(8), sample)

    def test_gates_strict_relative_inclusive_absolute_historical(self):
        bases = baselines()
        self.assertTrue(gates(summary(), bases)['main'])
        self.assertFalse(gates(summary(), bases)['historical'])
        self.assertTrue(gates(summary(de=-.05), bases)['historical'])
        for arm, bounds in PUBLISHED.items():
            for k, cutoff in bounds.items():
                with self.subTest(arm=arm, k=k):
                    ref = copy.deepcopy(bases)
                    g = summary()
                    g['overall'][k] = cutoff
                    self.assertFalse(gates(g, ref)['relative'][arm][k])
                    g = summary()
                    ref[arm]['overall'][k] = g['overall'][k]
                    self.assertFalse(gates(g, ref)['relative'][arm][k])
        for k, v in [('de_direction', .109999999), ('mmd_u', .080000001), ('variogram', .006500001)]:
            g = summary()
            g['overall'][k] = v
            self.assertFalse(gates(g, bases)['non_des_absolute'][k])
        g = summary(de=0, css=.005)
        self.assertTrue(gates(g, bases)['strict'])
        g['batches']['eval3']['mean']['de_score'] = -.00001
        self.assertFalse(gates(g, bases)['strict'])

    def test_benchmark_and_generalization_filter(self):
        iso = 'Route2-B-iso-zero-a075'
        g = {a: summary() for a in (B0, CP, REFERENCE, iso)}
        d = {a: dict(main=True) for a in g}
        g[REFERENCE]['overall']['score'] = 99
        g[iso]['overall']['score'] = 98
        g[CP]['overall']['score'] = 56
        self.assertEqual(selection(g, d)['finalists'], [B0])  # eval23 equality
        g[CP]['eval23']['score'] = 55
        g[iso]['eval23']['score'] = 55
        self.assertEqual(selection(g, d)['finalists'], [CP])
        d[CP]['main'] = False
        self.assertEqual(selection(g, d)['finalists'], [B0, iso])
        d[CP]['main'] = True
        g[iso]['eval23']['score'] = 55.00001
        self.assertEqual(selection(g, d)['selected'], iso)
        g[CP]['overall']['score'] = g[B0]['overall']['score']
        self.assertEqual(selection(g, d)['benchmark'], B0)
        g[CP]['overall']['mmd_u'] -= .00001
        self.assertEqual(selection(g, d)['benchmark'], CP)
        g[CP]['overall']['score'] -= .00001
        self.assertEqual(selection(g, d)['benchmark'], B0)
        d[B0]['main'] = False
        with self.assertRaises(ValueError):
            selection(g, d)

    def test_bucket_ties_and_open_preference_margins(self):
        a, b, three = 'Route2-A-v2-zero', 'Route2-B-iso-growth-a100', 'Route3-v2-zero'
        g = {k: summary(score=s) for k, s in [(B0, 52), (CP, 54), (a, 54.375), (b, 54), (three, 54.875)]}
        d = {k: dict(main=True) for k in g}
        g[CP]['eval23']['score'] = 53
        for k in (a, b, three):
            g[k]['eval23']['score'] = 55
        g[CP]['overall']['mmd_u'] -= .001
        self.assertEqual(selection(g, d)['selected'], CP)
        g[b]['overall']['mmd_u'] -= .002
        self.assertEqual(selection(g, d)['selected'], b)
        g[three]['overall']['score'] = 55.
        self.assertEqual(selection(g, d)['selected'], three)
        g[a]['overall']['score'] = 54.5
        self.assertEqual(selection(g, d)['selected'], a)

    def test_paired_differences_and_missing_pair(self):
        jobs_ = jobs()
        rows = []
        for batch in ('eval1', 'eval2', 'eval3'):
            for j in jobs_:
                g = baselines().get(j['arm'], summary())
                row = dict(g['overall'], **j, batch=batch)
                if j['arm'] == CP:
                    row['score'] += {31: 1, 53: 2, 79: 3}[j['train_seed']] + (3 if batch == 'eval1' else 0)
                rows.append(row)
        np.random.default_rng(42).shuffle(rows)
        r = summarize(rows, jobs_)
        self.assertEqual(r['cp10k_mean_difference']['eval1']['score'], 5)
        self.assertEqual(r['cp10k_mean_difference']['eval23']['score'], 2)
        self.assertEqual(r['cp10k_mean_difference']['overall']['score'], 3)
        self.assertEqual(r['groups'][CP]['by_training_seed']['79']['overall']['score'], 58)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], jobs_)
        with self.assertRaises(ValueError):
            summarize([*rows[:-1], rows[0]], jobs_)
