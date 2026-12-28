"""Default 1.1 forecast, growth-only counterfactual, and the historical profile."""
from dataclasses import replace
import unittest
import anndata as ad
import numpy as np
from scipy import sparse
import torch

from virtual_embryo import __version__,load_model
from virtual_embryo.pipeline import forecast
from virtual_embryo.release import current_manifest
from virtual_embryo.representation import encode_cohort


class Release110Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.main = load_model()
        rng = np.random.default_rng(411)
        x = sparse.random(24, cls.main.encoder.n_output_genes, density=.08, random_state=rng,format="csr",dtype=np.float32)
        cells = ad.AnnData(x)
        cells.var_names = cls.main.encoder.output_genes
        cells.obs["celltype"] = ["Blood","LV-CM","NCC"]*8
        cls.cohort = encode_cohort(cells, cls.main.encoder, cls.main.dynamics.type_vocab)

    def test_selected_model_and_output_defaults(self):
        main = self.main
        self.assertEqual(main.profile, __version__)
        self.assertEqual(main.dynamics.config.dissipative_center_mode, "moving")
        self.assertEqual(main.terminal_delta is not None, current_manifest()["winner"] == "M1")
        result = forecast(main,self.cohort)
        linear=result.output.expression.copy()
        linear.data=np.expm1(linear.data)
        np.testing.assert_allclose(np.asarray(linear.sum(axis=1)).ravel(),10000,rtol=1.e-4)
        torch.testing.assert_close(result.prior.weight,result.endpoint.weight,rtol=0.,atol=0.)
        if main.terminal_delta is None:
            self.assertIs(result.endpoint,result.prior)
        else:
            expected=result.prior.z+torch.from_numpy(result.prior.type_probs.numpy()@main.terminal_delta)
            self.assertTrue(torch.equal(result.endpoint.z,expected))
            torch.testing.assert_close(result.endpoint.type_probs,main.dynamics.motion.type_probs(main.dynamics.to_work(expected)))

    def test_second_day_zero_only_removes_growth(self):
        base=forecast(self.main,self.cohort,calibration="none")
        zero=forecast(load_model(branch="zero"),self.cohort)
        self.assertTrue(torch.equal(base.prior.z,zero.prior.z))
        self.assertTrue(torch.equal(base.prior.type_probs,zero.prior.type_probs))
        self.assertTrue(torch.allclose(zero.prior.weight,torch.full_like(zero.prior.weight,1/len(zero.prior.weight))))
        self.assertFalse(torch.allclose(base.prior.weight,zero.prior.weight))

    def test_explicit_historical_profile(self):
        old=load_model(profile="1.0.0")
        self.assertEqual(old.profile,"1.0.0")
        self.assertEqual(old.dynamics.config.dissipative_center_mode,"pooled")
        self.assertEqual(old.gamma,.5)
        with self.assertRaises(ValueError):load_model(profile="unknown")


if __name__=="__main__":
    unittest.main()
