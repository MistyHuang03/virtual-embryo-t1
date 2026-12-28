"""Portable interface checks; needs only requirements.txt and the model bundle."""

from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from scipy import sparse

try:
    from .encoder_decoder import EncoderDecoder
except ImportError:
    from encoder_decoder import EncoderDecoder


class InterfaceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = EncoderDecoder.load()
        rng = np.random.default_rng(41)
        cls.x = np.where(rng.random((7, cls.model.n_input_genes)) < 0.2,
                         rng.uniform(0, 2, (7, cls.model.n_input_genes)), 0).astype(np.float32)

    def test_column_alignment(self):
        model = self.model
        expected = model.encode(sparse.csr_matrix(self.x), model.input_genes)
        order = np.random.default_rng(8).permutation(model.n_input_genes)
        names = np.asarray(model.input_genes)[order]
        got = model.encode(sparse.csr_matrix(self.x[:, order]), names)
        np.testing.assert_array_equal(got, expected)
        extra_x = sparse.hstack([sparse.csr_matrix(self.x), sparse.csr_matrix((len(self.x), 1), dtype=np.float32)], format="csr")
        np.testing.assert_array_equal(model.encode(extra_x, [*model.input_genes, "__extra_gene__"]), expected)

    def test_missing_and_duplicate_genes(self):
        model = self.model
        with self.assertRaises(ValueError):
            model.encode(self.x[:, :-1], model.input_genes[:-1])
        names = list(model.input_genes)
        names[-1] = names[0]
        with self.assertRaises(ValueError):
            model.encode(self.x, names)

    def test_batch_sizes_and_empty_arrays(self):
        model = self.model
        z = model.encode(self.x, model.input_genes)
        np.testing.assert_allclose(model.encode(self.x, model.input_genes, batch_size=2), z, rtol=0, atol=2e-5)
        np.testing.assert_allclose(model.decode(z, batch_size=2), model.decode(z), rtol=2e-5, atol=2e-6)
        self.assertEqual(model.encode(self.x[:0], model.input_genes).shape, (0, model.latent_dim))
        self.assertEqual(model.decode(z[:0]).shape, (0, model.n_output_genes))
        params = model.decode(z[:0], return_parameters=True)
        self.assertTrue(all(v.shape == (0, model.n_output_genes) for v in params.values()))

    def test_invalid_values(self):
        model = self.model
        x = self.x.copy()
        x[0, 0] = -1
        with self.assertRaises(ValueError):
            model.encode(x, model.input_genes)
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.encode(x, model.input_genes)
        for z in (np.zeros((3, model.latent_dim + 1)), np.full((3, model.latent_dim), np.inf)):
            with self.assertRaises(ValueError):
                model.decode(z)
        for batch_size in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                model.decode(np.zeros((1, model.latent_dim)), batch_size=batch_size)

    def test_continuous_recovery(self):
        params = self.model.decode(self.model.encode(self.x, self.model.input_genes), return_parameters=True)
        self.assertEqual(params["X"].shape, (len(self.x), self.model.n_output_genes))
        self.assertTrue(np.isfinite(params["X"]).all())
        np.testing.assert_allclose(params["X"], params["probability"] * params["positive_mean"], rtol=1e-6, atol=1e-7)
        self.assertTrue(np.all((params["probability"] >= 0) & (params["probability"] <= 1)))
        self.assertTrue(np.all(params["X"] >= 0))

    def test_moved_bundle_and_checksum(self):
        with tempfile.TemporaryDirectory(prefix="encoder_decoder_check_") as tmp:
            target = Path(tmp) / "model"
            target.mkdir()
            for name in ("model.npz", "metadata.json", "selected_genes.txt", "output_genes.txt"):
                shutil.copy2(self.model.model_dir / name, target / name)
            moved = EncoderDecoder.load(target)
            self.assertEqual(moved.model_id, self.model.model_id)
            z = self.model.encode(self.x, self.model.input_genes)
            np.testing.assert_array_equal(moved.decode(z), self.model.decode(z))
            with (target / "selected_genes.txt").open("a", encoding="utf-8") as handle:
                handle.write("__unexpected_gene__\n")
            with self.assertRaises(ValueError):
                EncoderDecoder.load(target)


if __name__ == "__main__":
    unittest.main(verbosity=2)
