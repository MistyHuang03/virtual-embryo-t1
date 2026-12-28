import unittest

import numpy as np

from embryo_dynamics.route6_model import Calibration, statistics
from embryo_dynamics.route6_protocol import choose


class Route6Tests(unittest.TestCase):
    def test_pooled_variance_and_shrinkage(self):
        # Both eligible groups have p=q=2 and e=1, with residual means 0 and 4.
        s = statistics([[0],[2],[0],[2],[30]],list('AABBC'),
                       [[0],[2],[4],[6],[80],[90]],list('AABBDD'))
        self.assertEqual(s['C_plus'],['A','B'])
        self.assertEqual((s['sigma2'],s['tau2'],s['alpha']),(2.,6.,1.))
        np.testing.assert_array_equal(s['r0'],[2.])
        np.testing.assert_array_equal(s['w'],[.75,.75,0,0])
        np.testing.assert_array_equal(s['delta'],[[.5],[3.5],[2],[2]])
        cal = Calibration.from_stats(s)
        z = np.array([[10.],[20.],[30.],[40.]])
        np.testing.assert_array_equal(cal.apply(z,list('ABCD'),.5),z+[[.25],[1.75],[1.],[1.]])
        np.testing.assert_array_equal(cal.apply(z,list('ZZZZ'),1),z+2)

    def test_scale_and_inference_source_center(self):
        x = np.array([[0.,0.],[2.,2.]])
        s = statistics(x,['A','A'],2*x,['A','A'])
        self.assertEqual((s['alpha'],s['tau2'],s['sum_w']),(1.1,0.,0.))
        self.assertEqual(statistics(x,['A','A'],.5*x,['A','A'])['alpha'],.9)
        z = np.array([[18.,6.],[20.,4.],[-100.,40.]])
        labels = ['A','A','other']
        out = Calibration.from_stats(s).apply(z,labels,.5)
        np.testing.assert_allclose(out[:2].mean(0),[19.5,5.5])
        np.testing.assert_allclose(out[1]-out[0],(z[1]-z[0])*1.1**.5)
        np.testing.assert_allclose(out[2],z[2]+.5)

    def test_identity_and_unidentified(self):
        with self.assertRaises(ValueError):
            statistics([[0.]],['A'],[[1.]],['A'])
        z = np.array([[1e16],[.125],[3.]])
        s = statistics(z,['A']*3,z,['A']*3)
        cal = Calibration.from_stats(s)
        self.assertEqual(s['sum_w'],0.)
        np.testing.assert_array_equal(cal.apply(z,['A']*3,1),z)
        np.testing.assert_array_equal(cal.apply(z,['A']*3,0),z)

    def test_gamma_selection(self):
        def pair(sw,ok=True,var=1.):
            return {k:dict(metrics=dict(sw=s,variance_ratio=var),expression=dict(passed=v))
                    for k,s,v in [('zero',sw-.2,True),('growth',sw+.2,ok)]}
        self.assertEqual(choose({1.:pair(1.),.5:pair(1.009)}),.5)
        self.assertEqual(choose({1.:pair(1.),.5:pair(1.02)}),1.)
        self.assertEqual(choose({1.:pair(.4,var=.84),.5:pair(1.1)}),.5)
        self.assertIsNone(choose({1.:pair(1.,False),.5:pair(1.,var=1.16)}))


if __name__ == '__main__':
    unittest.main()
