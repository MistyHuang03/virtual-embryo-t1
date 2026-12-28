"""Regression cases for the public four-module interface. Run with unittest discover -s tests/v1."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import anndata as ad
import numpy as np
from scipy import sparse
import torch

from virtual_embryo.calibration import calibrate, fit_calibration
from virtual_embryo.dynamics import advance_one_day
from virtual_embryo.evaluate import evaluate
from virtual_embryo.expression import recover_expression, sample_expression
from virtual_embryo.pipeline import forecast
from virtual_embryo.release import load_model
from virtual_embryo.representation import encode_cohort


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = load_model()
        genes = cls.model.encoder.output_genes
        rng = np.random.default_rng(42)
        counts = sparse.random(12, len(genes), density=.04, format="csr", random_state=rng)
        expression = counts.multiply(10000 / counts.sum(axis=1)).tocsr()
        expression.data = np.log1p(expression.data).astype("float32")
        cls.cells = ad.AnnData(expression)
        cls.cells.var_names = genes
        cls.cells.obs["celltype"] = ["LV-CM", "RV-CM", "V-CM", "Blood"] * 3
        cls.cohort = cls.encode(cls.cells)
        cls.source = cls.cohort.snapshot
        cls.prior = advance_one_day(cls.model.dynamics, cls.source, 591)

    @classmethod
    def encode(cls, cells):
        return encode_cohort(cells, cls.model.encoder, cls.model.dynamics.type_vocab)

    def test_alignment_and_coarse_types(self):
        permuted = self.encode(self.cells[:, ::-1].copy())
        np.testing.assert_array_equal(permuted.snapshot.z, self.source.z)
        self.assertEqual((permuted.expression != self.cohort.expression).nnz, 0)
        decoded = np.array(self.source.type_vocab)[self.source.cell_type]
        self.assertEqual(decoded.tolist(), ["Ventricular_CM", "Ventricular_CM", "Ventricular_CM", "Blood"] * 3)

    def test_bad_labels_or_missing_genes(self):
        invalid = self.cells.copy()
        invalid.obs["celltype"] = "unknown"
        with self.assertRaises(ValueError):
            self.encode(invalid)
        with self.assertRaises(ValueError):
            self.encode(self.cells[:, 1:])

    def test_rejects_misaligned_barcodes_and_coordinates(self):
        with self.assertRaises(ValueError):
            replace(self.cohort, barcodes=self.cohort.barcodes[:-1])
        with self.assertRaises(ValueError):
            calibrate(self.source, replace(self.prior, representation_id="other"), self.model.calibration)

    def test_calibration_components_combine_without_changing_mass(self):
        modes = {mode: calibrate(self.source, self.prior, self.model.calibration, mode=mode)
                 for mode in ("none", "shift", "scale", "full")}
        self.assertIs(modes["none"], self.prior)
        torch.testing.assert_close(modes["shift"].z + modes["scale"].z - self.prior.z, modes["full"].z)
        for label in self.source.cell_type.unique():
            rows = self.source.cell_type == label
            torch.testing.assert_close(modes["scale"].z[rows].mean(0), self.prior.z[rows].mean(0))
            shift = modes["shift"].z[rows] - self.prior.z[rows]
            torch.testing.assert_close(shift, shift[0].expand_as(shift))
        for endpoint in modes.values():
            self.assertIs(endpoint.weight, self.prior.weight)
            self.assertIs(endpoint.type_probs, self.prior.type_probs)

    def test_fitting_and_forecast_use_distinct_times(self):
        with self.assertRaises(ValueError):
            fit_calibration(self.source, self.prior, self.source)
        early = replace(self.source, time=0)
        with self.assertRaises(ValueError):
            forecast(self.model, replace(self.cohort, snapshot=early))
        future = replace(self.source, time=2)
        with self.assertRaises(ValueError):
            advance_one_day(self.model.dynamics, future, 17)

    def test_output_only_controls_preserve_endpoints(self):
        full = forecast(self.model, self.cohort)
        equal = forecast(self.model, self.cohort, equal_weights=True)
        scaled = forecast(self.model, self.cohort, cp10k=True)
        legacy = forecast(self.model, self.cohort, decoder="transfer")
        for other in (equal, scaled, legacy):
            np.testing.assert_array_equal(full.endpoint.z, other.endpoint.z)
            np.testing.assert_array_equal(full.endpoint.weight, other.endpoint.weight)
        np.testing.assert_array_equal(equal.output.source_indices, np.arange(len(self.source.z)))
        for other in (scaled, legacy):
            np.testing.assert_array_equal(full.output.source_indices, other.output.source_indices)
            np.testing.assert_allclose(other.output.expression.expm1().sum(1), 10000., rtol=2e-6)
        np.testing.assert_array_equal(full.output.expression.indptr, scaled.output.expression.indptr)
        np.testing.assert_array_equal(full.output.expression.indices, scaled.output.expression.indices)
        self.assertFalse(np.allclose(full.output.expression.expm1().sum(1), 10000.))

    def test_default_draws_only_from_selected_endpoints(self):
        # Repeated descendants of one origin receive independent draws. Origin expression is never copied.
        weight = torch.zeros_like(self.prior.weight)
        weight[0] = 1.
        endpoint = replace(self.prior, weight=weight)
        cohort = replace(self.cohort, expression=sparse.csr_matrix(self.cohort.expression.shape))
        def draw(c):
            return recover_expression(self.model.encoder, c, endpoint,
                                      np.random.default_rng(42), np.random.default_rng(17))
        original, empty = draw(self.cohort), draw(cohort)
        self.assertTrue(np.all(original.source_indices == 0))
        self.assertEqual((original.expression != empty.expression).nnz, 0)
        self.assertGreater((original.expression[0] != original.expression[1]).nnz, 0)
        same = sample_expression(self.model.encoder, endpoint.z.numpy()[original.source_indices],
                                 np.random.default_rng(17))
        self.assertEqual((original.expression != same).nnz, 0)

    def test_sampler_matches_dense_oracle_across_block_boundary(self):
        encoder = self.model.encoder
        z = np.tile(self.source.z.numpy(), (6, 1))[:67]
        params = encoder.decode(z, batch_size=64, return_parameters=True)
        cap = encoder._arrays["positive_max"]
        p = params["probability"]
        rng = np.random.default_rng(29)
        row, col = np.where(rng.random(p.shape) < p)
        mu, sd = params["positive_log_mean"][row, col], np.exp(params["positive_log_sd"][row, col])
        draws = np.exp(np.minimum(mu + sd * rng.standard_normal(len(row)), np.log(np.maximum(cap[col], 1e-12))))
        expected = np.zeros_like(p)
        expected[row, col] = np.minimum(draws, cap[col])
        actual = sample_expression(encoder, z, np.random.default_rng(29))
        np.testing.assert_array_equal(actual.toarray(), expected)

    def test_custom_h5ad_command_and_no_clobber(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, dest = root / "source.h5ad", root / "forecast"
            self.cells[:, ::-1].copy().write_h5ad(source)
            command = [sys.executable, "-B", "-m", "virtual_embryo", "--input", str(source),
                       "--output", str(dest), "--calibration", "shift", "--equal-weights"]
            subprocess.run(command, capture_output=True, check=True)
            record = json.loads((dest / "run.json").read_text())
            self.assertFalse(record["reference_rows"])
            self.assertEqual(record["decoder"], "sampled")
            self.assertFalse(record["cp10k"])
            predicted = ad.read_h5ad(dest / "prediction.h5ad")
            self.assertEqual(predicted.shape, self.cells.shape)
            np.testing.assert_array_equal(predicted.obs["E9.5_source_barcode"], self.cohort.barcodes)
            with self.assertRaises(ValueError):
                evaluate(dest)
            retry = subprocess.run(command, capture_output=True)
            self.assertNotEqual(retry.returncode, 0)
            self.assertIn(b"FileExistsError", retry.stderr)
            self.assertEqual(record, json.loads((dest / "run.json").read_text()))


if __name__ == "__main__":
    unittest.main()
