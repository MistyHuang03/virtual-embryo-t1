import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if any(find_spec(module) is None for module in ('anndata', 'scipy', 'sklearn')):
    raise unittest.SkipTest('T1 reference checks use the optional expression-scoring requirements.')

from scipy import sparse

from embryo_dynamics.t1_baselines import evaluate, pseudobulk_shift, target_halves


class T1ReferenceTests(unittest.TestCase):
    def test_shift_by_raw_type_clips_and_keeps_unseen_cells(self):
        previous = np.array([[4, 0], [2, 0], [0, 3]], dtype=np.float32)
        last = np.array([[1, 0], [3, 2], [4, 1], [1, 7]], dtype=np.float32)
        expected = [[0, 1], [2, 3], [8, 0], [1, 7]]
        for matrix in (np.asarray, sparse.csr_matrix):
            anchor = matrix(last.copy())
            result = pseudobulk_shift(matrix(previous), ['u', 'u', 'v'], anchor, ['u', 'u', 'v', 'new'])
            np.testing.assert_array_equal(result, expected)
            np.testing.assert_array_equal(anchor.toarray() if sparse.issparse(anchor) else anchor, last)

    def test_split_half_indices_match_public_permutation(self):
        pool = np.array([3, 1, 20, 6, 9])
        a, b = target_halves(pool, seed=0)
        np.testing.assert_array_equal(a, [20, 9])
        np.testing.assert_array_equal(b, [6, 3, 1])
        with self.assertRaises(ValueError):
            target_halves([1, 2, 2, 4])

    def test_ceiling_cannot_reuse_truth(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            with self.assertRaisesRegex(ValueError, 'disjoint'):
                evaluate(path, path, [3, 4], [3, 5], path / 'scores')
            self.assertFalse((path / 'scores').exists())

    def test_missing_type_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Missing'):
            pseudobulk_shift(np.ones((1, 2)), [None], np.ones((1, 2)), ['u'])


if __name__ == '__main__':
    unittest.main()
