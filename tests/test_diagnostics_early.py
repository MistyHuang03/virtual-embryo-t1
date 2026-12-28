import unittest
from importlib.util import find_spec

import numpy as np
import torch

if any(find_spec(module) is None for module in ('anndata', 'scipy', 'sklearn')):
    raise unittest.SkipTest('Early audits require the optional expression-scoring dependencies.')

from embryo_dynamics._early_expression import _shift_block
from embryo_dynamics.contracts import Prediction, Snapshot
from embryo_dynamics.diagnostics_early import centroid_displacements, training_geometry
from embryo_dynamics.real_t1 import Stage


class EarlyDiagnosticTests(unittest.TestCase):
    def test_weighted_endpoint_follows_source_labels_and_unweighted_origin(self):
        labels = torch.arange(2).repeat_interleave(20)
        start = torch.zeros(40, 2, dtype=torch.float64)
        start[1:20, 1] = 2
        origin = start[:20].mean(0)
        end = start.clone()
        end[:20] = origin
        end[0, 0] += 1
        end[1:20, 0] -= 1
        truth = start.clone()
        truth[:20, 0] += 1
        weight = torch.ones(40, dtype=start.dtype)
        weight[0] = 57
        probs = torch.nn.functional.one_hot(1 - labels, 2).to(start.dtype)
        vocab = ('a', 'b')
        forecast = Prediction(end, weight / weight.sum(), probs, 1, 'test', vocab)
        result = centroid_displacements(Snapshot(start, labels, 0, 'test', vocab),
                                        Snapshot(truth, labels, 1, 'test', vocab), forecast)
        a = result['by_source_label']['a']
        self.assertAlmostEqual(a['cosine'], 1.)
        self.assertAlmostEqual(a['predicted_length'], .5)
        self.assertIsNone(result['by_source_label']['b']['cosine'])

    def test_shift_is_fitted_on_train_and_clipping_uses_observed_target(self):
        x = np.array([[1., 3.], [9., 7.], [4., 5.]])
        y = np.array([[3., 1.], [0., 0.], [8., 4.]])
        types = [np.array(['a', 'a', 'old']), np.array(['a', 'a', 'new'])]
        train = [np.array([True, False, False])] * 2
        shifted, clip = _shift_block(x, y, train, types, ['a'])
        np.testing.assert_array_equal(shifted, [[11., 5.], [4., 5.]])
        np.testing.assert_array_equal(clip, [[4., 4.], [4., 1.]])

    def test_geometry_uses_equal_stage_mass_and_excludes_holdout(self):
        def stage(z, types, split):
            return Stage(np.array(z), np.array(types), np.array(split), None, 0, 'test')
        early = stage([[0, 0], [4, 0], [1000, 1000]], ['a', 'b', 'c'], ['train', 'train', 'test'])
        late = stage([[3, 1], [3, 1], [3, 1]], ['new'] * 3, ['train'] * 3)
        info = training_geometry([early, late])
        np.testing.assert_allclose(info['center'], [2.5, .5])
        self.assertEqual(info['nearest_E85_train_centroid']['new'], dict(raw='b', isotropic='b', zscore='b'))
