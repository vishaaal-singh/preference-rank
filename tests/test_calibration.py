import tempfile
from pathlib import Path
import unittest

import numpy as np

from src.calibration import calibrate, fit_temperature, load_temperatures, save_temperatures
from src.calibration_data import verify_isolation
from src.fit_calibration import reliability, metrics
from src.final_evaluation import evaluate_frozen_arrays
from src.symmetric_inference import map_swapped, symmetric_probabilities


class CalibrationTests(unittest.TestCase):
    def test_identity_normalization_and_positive_temperature(self):
        p=np.array([[.6,.25,.15],[.2,.3,.5]])
        np.testing.assert_allclose(calibrate(p,1),p,atol=1e-15)
        for t in (.01,.5,2,100):
            self.assertTrue(np.isfinite(calibrate(p,t)).all())
            np.testing.assert_allclose(calibrate(p,t).sum(1),1)
        for t in (0,-1,np.nan,np.inf):
            with self.assertRaises(ValueError):
                calibrate(p,t)

    def test_extreme_logits_and_zeros(self):
        logits=np.array([[10000.,-10000.,0.],[-50000.,-50001.,-49999.]])
        p=calibrate(logits,.05,"logits")
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(p.sum(1),1)
        zero=calibrate([[1.,0.,0.]],2)
        self.assertTrue((zero>0).all())
        np.testing.assert_allclose(zero.sum(1),1)

    def test_argmax_logit_probability_equivalence_and_swap(self):
        z=np.array([[2.,-1.,.5],[-2.,3.,1.]])
        p=calibrate(z,1,"logits")
        q=map_swapped(p)
        for t in (.5,1.,2.5):
            a=calibrate(z,t,"logits")
            np.testing.assert_allclose(a,calibrate(p,t),atol=1e-12)
            np.testing.assert_array_equal(a.argmax(1),z.argmax(1))
            np.testing.assert_allclose(calibrate(q,t),map_swapped(calibrate(p,t)),atol=1e-15)
            sym=symmetric_probabilities(p,q)
            np.testing.assert_allclose(calibrate(sym,t),map_swapped(calibrate(symmetric_probabilities(q,p),t)))
    
    def test_fit_reproducibility_artifact_roundtrip(self):
        z=np.array([[2.,0.,0.],[2.,0.,0.],[0.,2.,0.],[0.,0.,2.]])
        y=np.array([0,1,1,2])
        a=fit_temperature(z,y,"logits")
        self.assertEqual(a,fit_temperature(z,y,"logits"))
        self.assertLessEqual(a["fitted_nll"],a["identity_nll"])
        self.assertTrue(a["converged"])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"temperature.json"
            artifact={"class_order":["A wins","B wins","Tie"],"models":{"E1":a}}
            save_temperatures(path,artifact)
            self.assertEqual(load_temperatures(path),artifact)

    def test_ece_brier_and_maximum_error(self):
        y=np.array([0,1])
        p=np.array([[.8,.1,.1],[.7,.2,.1]])
        r=reliability(y,p)
        self.assertAlmostEqual(r["ece"],.45)
        self.assertAlmostEqual(r["mce"],.7)
        self.assertEqual(sum(b["count"] for b in r["bins"]),2)
        self.assertAlmostEqual(metrics(y,p,p)["brier"],(.06+1.14)/2)

    def test_dataset_isolation(self):
        def row(identifier,prompt):
            return {"audit":{"id":identifier,"normalized_prompt":prompt},"target":0}
        self.assertEqual(len(verify_isolation([row(1,["a"])],[row(2,["b"])],[row(3,["c"])])[2][0]),1)
        with self.assertRaises(ValueError):
            verify_isolation([row(1,["a"])],[row(2,["b"])],[row(3,["a"])])
        with self.assertRaises(ValueError):
            verify_isolation([row(1,["a"])],[row(2,["b"])],[row(1,["c"])])

    def test_final_metric_engine_synthetic_only(self):
        p=np.array([[.6,.2,.2],[.2,.6,.2],[.2,.3,.5]])
        q=map_swapped(p)
        z,w=np.log(p),np.log(q)
        pairs={name:(z,w,p,q) for name in ("M2","M3","E1","E3")}
        temps={"class_order":["A wins","B wins","Tie"],
               "frozen_references":{"M0":{"probabilities":[1/3]*3},"M1":{"probabilities":[.4,.3,.3]}},
               "models":{name:{"temperature":1.5,"input_kind":"probabilities" if name in ("E2","E4","M3 symmetric") else "logits"}
                         for name in ("M2","M3","M3 symmetric","E1","E2","E3","E4")}}
        result=evaluate_frozen_arrays([0,1,2],[["p"],["p"],["r"]],[[9,1],[1,9],[2,2]],pairs,temps)
        self.assertEqual(len(result["metrics"]),16)
        self.assertEqual(result["metrics"]["E4 calibrated"]["max_tv"],0)
        self.assertIn("E4 minus E2 (calibrated)",result["comparisons"])
        self.assertIn("E4 minus M3 symmetric (calibrated)",result["comparisons"])
