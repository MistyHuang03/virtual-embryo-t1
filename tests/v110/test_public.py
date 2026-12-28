"""Public-only checks for the v1.1.0 reference adapter and report exports."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
from scipy import sparse

from virtual_embryo import load_model, release
from virtual_embryo.representation import encode_cohort
from report_graphics import export_distribution, export_sv


class PublicTests(unittest.TestCase):
    def test_missing_cache_round_trip_and_file_integrity(self):
        model = load_model()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            validation = root / "validation"
            validation.mkdir()
            f = root / "source.h5ad"
            a = ad.AnnData(sparse.random(12, model.encoder.n_output_genes, density=.01,
                                         random_state=19, format="csr", dtype=np.float32))
            a.var_names = model.encoder.output_genes
            a.obs["celltype"] = ["Blood","LV-CM","NCC"]*4
            a.write_h5ad(f)
            rows = np.array([7, 3, 5, 0])
            row_file = validation / "reference_rows.npy"
            np.save(row_file, rows)
            manifest = {"reference_h5ad_sha256": release.digest(f),
                        "validation": {"files": {row_file.name: release.digest(row_file)}}}
            with patch.object(release, "ASSETS", root), patch.object(release, "_manifest", return_value=manifest):
                actual = release.load_reference(model, f)
                expected = encode_cohort(a[rows], model.encoder, model.dynamics.type_vocab)
                np.testing.assert_array_equal(actual.barcodes, expected.barcodes)
                np.testing.assert_array_equal(actual.snapshot.cell_type, expected.snapshot.cell_type)
                np.testing.assert_array_equal(actual.snapshot.z, expected.snapshot.z)
                np.save(row_file, rows[::-1])
                with self.assertRaises(ValueError):
                    release.load_reference(model, f)
                np.save(row_file, rows)
                with f.open("ab") as stream:
                    stream.write(b"x")
                with self.assertRaises(ValueError):
                    release.load_reference(model, f)

    def test_report_plots_preserve_probability(self):
        rng = np.random.default_rng(51)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            x, y = rng.normal(size=(400, 2)), rng.normal(size=(500, 2))
            w = rng.uniform(.5, 1.5, size=400)
            export_distribution(root, x, y, w/w.sum())
            tab = np.loadtxt(root/"bins.csv", skiprows=1, delimiter=",")
            np.testing.assert_allclose(tab[:,4:].sum(0), [100.,100.])
            export_sv(root, [.02,.05], .045, .03, .08)
            for filename in ["distribution-plot.tex","svcm-plot.tex"]:
                self.assertIn(r"\end{tikzpicture}", (root/filename).read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()

