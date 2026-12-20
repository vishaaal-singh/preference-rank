import json
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from src.application.api import create_app, MAX_BODY_BYTES
from src.application import frontend
from src.inference import PreferenceRankEngine

ROOT=Path(__file__).resolve().parents[1]
SAMPLE={"prompt":"Explain gravity.","response_a":"Mass attracts mass.","response_b":"Gravity is light."}


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)
        cls.engine=PreferenceRankEngine(ROOT,device="cpu")
        cls.client=TestClient(create_app(cls.engine,ROOT))
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None,None,None)

    def test_health_and_registry(self):
        health=self.client.get("/health").json()
        self.assertEqual(health["status"],"ok")
        self.assertNotIn("augmented",health["loaded_artifacts"])
        r=self.client.get("/models").json()
        self.assertEqual(len(r["configurations"]),7)
        self.assertEqual(r["class_order"],["A wins","B wins","Tie"])

    def test_prediction_and_direct_parity(self):
        r=self.client.post("/predict",json={**SAMPLE,"include_pair":True})
        self.assertEqual(r.status_code,200)
        result=r.json()
        direct=self.engine.predict(**SAMPLE,include_pair=True)
        np.testing.assert_allclose(result["probabilities"],direct.probabilities,atol=1e-12)
        self.assertAlmostEqual(sum(result["probabilities"]),1)
        self.assertEqual(result["class_order"],["A wins","B wins","Tie"])
        self.assertEqual(result["final_order_discrepancy"],0)
        self.assertIn("m3",self.client.get("/health").json()["loaded_artifacts"])

    def test_multi_turn_and_invalid(self):
        r=self.client.post("/predict",json={"prompt":["one","two"],"response_a":["x",None],"response_b":["y","z"]})
        self.assertEqual(r.status_code,200)
        for payload in ({**SAMPLE,"mode":"wrong"},{**SAMPLE,"prompt":[]},{**SAMPLE,"response_a":123},
                        {**SAMPLE,"prompt":["a","b"]},{**SAMPLE,"response_a":"x"*100001},
                        {**SAMPLE,"prompt":["x"]*129,"response_a":["x"]*129,"response_b":["x"]*129}):
            self.assertEqual(self.client.post("/predict",json=payload).status_code,422)
        self.assertEqual(self.client.post("/predict",content=b"x"*(MAX_BODY_BYTES+1)).status_code,413)

    def test_swap_and_cache(self):
        a=self.client.post("/predict",json=SAMPLE).json()
        b=self.client.post("/predict",json={**SAMPLE,"response_a":SAMPLE["response_b"],"response_b":SAMPLE["response_a"]}).json()
        np.testing.assert_allclose(a["probabilities"],[b["probabilities"][1],b["probabilities"][0],b["probabilities"][2]])
        again=self.client.post("/predict",json=SAMPLE).json()
        self.assertEqual(a["probabilities"],again["probabilities"])
        self.assertEqual(len(self.engine._models),1)

    def test_artifact_error_sanitized(self):
        with patch.object(self.engine,"predict",side_effect=FileNotFoundError("C:/secret/model")):
            result=self.client.post("/predict",json=SAMPLE)
            self.assertEqual(result.status_code,503)
            self.assertNotIn("secret",result.text)

    def test_compare_and_research(self):
        r=self.client.post("/compare",json={**SAMPLE,"modes":["M3","M3 symmetric"]})
        self.assertEqual(r.status_code,200)
        self.assertEqual(len(r.json()["results"]),2)
        self.assertEqual(self.client.post("/compare",json={**SAMPLE,"modes":["lightweight","M3 symmetric"]}).status_code,422)
        result=self.client.get("/research/results").json()
        self.assertEqual(len(result["held_out"]["leaderboard"]),16)
        self.assertEqual(result["calibration"]["count"],1724)
        self.assertNotIn("checkpoint",json.dumps(result).lower())

    def test_ambiguity_serialization(self):
        result=self.engine.predict(**SAMPLE).to_dict()
        result.update(probabilities=[.4,.4,.2],predicted_preference="A/B ambiguous",maximal_classes=["A wins","B wins"],maximum_probability=.4)
        with patch.object(self.engine,"predict",return_value=type("Result",(),{"to_dict":lambda self:result})()):
            r=self.client.post("/predict",json=SAMPLE)
            self.assertEqual(r.json()["predicted_preference"],"A/B ambiguous")


class FrontendTests(unittest.TestCase):
    def test_payload_and_failure(self):
        self.assertEqual(frontend.payload('["p"]','["a"]','["b"]',True)["prompt"],["p"])
        self.assertIn("JSON arrays",frontend.evaluate("bad","a","b",True,"lightweight",True))
        with patch.object(frontend,"api_call",side_effect=ValueError("Backend unavailable")):
            self.assertIn("Backend unavailable",frontend.evaluate("p","a","b",False,"lightweight",True))
            self.assertIn("Backend unavailable",frontend.compare("p","a","b",False,True)[0])

    def test_frontend_cards(self):
        fake={"configuration":"M3 symmetric","probabilities":[.4,.4,.2],"predicted_preference":"A/B ambiguous",
              "maximum_probability":.4,"predictive_entropy":1.05,"latency_ms":12,"truncation":None,
              "calibrated":True,"temperature":.95,"symmetric":True,"device":"cpu",
              "raw_original_probabilities":[.6,.25,.15],"raw_remapped_swapped_probabilities":[.2,.55,.25],
              "raw_order_discrepancy":.4,"final_order_discrepancy":0}
        with patch.object(frontend,"api_call",return_value=fake):
            self.assertIn("A/B ambiguous",frontend.evaluate("p","a","b",False,"lightweight",True))
            self.assertIn("Raw TV",frontend.bias("p","a","b",False,"lightweight",True)[1])
        with patch.object(frontend,"api_call",return_value={"results":[fake,fake]}):
            self.assertEqual(len(frontend.compare("p","a","b",False,True)),2)

    def test_advanced_comparison_and_aggregate_figures(self):
        fake={"configuration":"M3","probabilities":[.4,.4,.2],"predicted_preference":"A/B ambiguous",
              "maximum_probability":.4,"predictive_entropy":1.05,"latency_ms":12,"truncation":None,
              "calibrated":True,"temperature":1.04,"symmetric":False,"device":"cpu"}
        with patch.object(frontend,"api_call",return_value={"results":[fake,fake]}) as call:
            frontend.compare("p","a","b",False,True,modes=["M3","E3"])
            self.assertEqual(call.call_args.args[1]["modes"],["M3","E3"])
        self.assertIn("data:image/png;base64,",frontend.research_figures())


class SwapTests(unittest.TestCase):
    def test_swap_preserves_text_and_clears_result(self):
        for a,b in [("first","second"),("","second"),("first",""),("", ""),("  caf? ?\n    return 1\n", "\t??\n")]:
            with self.subTest(a=a,b=b):
                self.assertEqual(frontend.swap_responses(a,b),(b,a,""))
                self.assertEqual(frontend.swap_responses(*frontend.swap_responses(a,b)[:2]),(a,b,""))

    def test_rendered_swap_event_binding(self):
        demo=frontend.build()
        config=demo.get_config_file()
        components={c["id"]:c for c in config["components"]}
        button=next(c["id"] for c in components.values() if c["props"].get("value")=="Swap responses")
        event=next(d for d in config["dependencies"] if [button,"click"] in d["targets"] or (button,"click") in d["targets"])
        self.assertEqual([components[i]["props"].get("label") for i in event["inputs"]],["Response A","Response B"])
        self.assertEqual(event["inputs"],event["outputs"][:2])
        self.assertEqual(components[event["outputs"][2]]["type"],"html")
        self.assertTrue(event["queue"])
