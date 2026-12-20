import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.inference import PreferenceRankEngine, PredictionRequest
from src.inference.schemas import preference
from src.inference.registry import require_hash, resolve
from src.calibration import calibrate
from src.symmetric_inference import symmetric_probabilities, map_swapped
from src.preprocessing import prepare_turns
from src.transformer_data import BalancedTokenizer, load_tokenizer

ROOT=Path(__file__).resolve().parents[1]


class InputTests(unittest.TestCase):
    def test_single_turn_unicode_code(self):
        record=PredictionRequest("π and code","def f():\n    return '中文'","β").record()
        self.assertEqual(record["features"]["candidate_a"][1]["content"],"def f():\n    return '中文'")
        self.assertEqual(record["features"]["candidate_b"][1]["content"],"β")

    def test_multiturn_markers(self):
        r=PredictionRequest(["a"," "],[None," "],["x","[MISSING_RESPONSE]"]).record()
        self.assertEqual(r["features"]["candidate_a"][1]["content"],"[MISSING_RESPONSE]")
        self.assertEqual(r["features"]["candidate_a"][3]["content"],"[BLANK_TURN]")
        self.assertEqual(r["audit"]["null_turn_indices"]["response_a"],[0])
        self.assertEqual(r["audit"]["null_turn_indices"]["response_b"],[])

    def test_invalid_inputs(self):
        for p,a,b in [([],[],[]),("", "a","b"),(None,"a","b"),(["a","b"],["a"],["a","b"]),
                      ("p",1,"b"),("p","a"*100001,"b"),(["p"]*129,["a"]*129,["b"]*129)]:
            with self.subTest(p=str(p)[:20]):
                with self.assertRaises(ValueError):
                    PredictionRequest(p,a,b).record()
        with self.assertRaises(ValueError):
            resolve("unknown")

    def test_exact_ties(self):
        self.assertEqual(preference([.4,.4,.2]),("A/B ambiguous",("A wins","B wins")))
        self.assertEqual(preference([.2,.2,.6]),("Tie",("Tie",)))

    def test_missing_and_bad_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"missing"
            with self.assertRaises(FileNotFoundError):
                require_hash(p,"0"*64)
            p.write_text("x")
            with self.assertRaises(ValueError):
                require_hash(p,"0"*64)

    def test_balanced_long_truncation(self):
        pipeline=BalancedTokenizer(load_tokenizer(ROOT/"models/deberta-v3-small"))
        record=PredictionRequest("p","word "*3000,"other "*3000).record()
        s=pipeline.tokenize(record)
        e=pipeline.encode(s,512)
        self.assertLessEqual(len(e.input_ids),512)
        self.assertGreater(e.full_length,512)
        self.assertEqual(pipeline.encode(s.swapped(),512).retained_content,
                         tuple((p,b,a) for p,a,b in e.retained_content))


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)
        cls.engine=PreferenceRankEngine(ROOT,device="cpu")
        cls.initially_lazy=not cls.engine._models

    def test_engine_lazy_repeated_classical_symmetry(self):
        self.assertTrue(self.initially_lazy)
        engine=self.engine
        a=engine.predict("Why?","Because.","No.",include_pair=True)
        b=engine.predict("Why?","No.","Because.",include_pair=True)
        np.testing.assert_allclose(a.probabilities,map_swapped(b.probabilities),atol=1e-12,rtol=0)
        self.assertAlmostEqual(sum(a.probabilities),1)
        self.assertEqual(a.final_order_discrepancy,0)
        self.assertEqual(a.configuration,"M3 symmetric")
        self.assertTrue(a.calibrated)
        self.assertEqual(a.device,"cpu")
        self.assertEqual(a.probabilities,engine.predict("Why?","Because.","No.").probabilities)
        self.assertIsNotNone(json.loads(json.dumps(a.to_dict()))["probabilities"])
        self.assertEqual(len(engine._models),1)

    def test_frozen_classical_development_alignment(self):
        from src.fit_calibration import classical_predictions
        with gzip.open(ROOT/"data/splits/development_validation.jsonl.gz","rt",encoding="utf-8") as data:
            row=json.loads(next(data))
        p=[m["content"] for m in row["features"]["candidate_a"][::2]]
        a=[m["content"] for m in row["features"]["candidate_a"][1::2]]
        b=[m["content"] for m in row["features"]["candidate_b"][1::2]]
        for key,values in (("prompt",p),("response_a",a),("response_b",b)):
            for i in row["audit"]["null_turn_indices"][key]: values[i]=None
            for i in row["audit"]["blank_turn_indices"][key]: values[i]=""
        reference,_=classical_predictions([row],ROOT/"models/baseline")
        for mode in ("M2","M3","M3 symmetric"):
            base=reference["M3" if mode=="M3 symmetric" else mode]
            expected=symmetric_probabilities(base[2],base[3])[0] if mode=="M3 symmetric" else base[2][0]
            np.testing.assert_allclose(self.engine.predict(p,a,b,mode,False).probabilities,expected,atol=1e-12)

    def test_transformer_cpu_frozen_adapter(self):
        engine=self.engine
        a=engine.predict("Explain gravity.","Mass attracts mass.","Gravity is light.","contextual",include_pair=True)
        b=engine.predict("Explain gravity.","Gravity is light.","Mass attracts mass.","contextual")
        self.assertEqual(a.configuration,"E4")
        self.assertEqual(a.final_order_discrepancy,0)
        np.testing.assert_allclose(a.probabilities,map_swapped(b.probabilities),atol=1e-6)
        self.assertEqual(a.probabilities,engine.predict("Explain gravity.","Mass attracts mass.","Gravity is light.","contextual").probabilities)
        self.assertIsNotNone(a.truncation)
        ordinary=engine.predict("Explain gravity.","Mass attracts mass.","Gravity is light.","E3",False)
        np.testing.assert_allclose(ordinary.probabilities,a.raw_original_probabilities,atol=1e-6)
        expected=calibrate(symmetric_probabilities(a.raw_original_probabilities,map_swapped(a.raw_remapped_swapped_probabilities)),a.temperature)
        np.testing.assert_allclose(a.probabilities,expected,atol=1e-12)

    def test_transformer_development_alignment(self):
        from src.calibration_gpu import paired_logits
        from src.inference.registry import resolve
        with gzip.open(ROOT/"data/splits/development_validation.jsonl.gz","rt",encoding="utf-8") as stream:
            row=json.loads(next(stream))
        p=[m["content"] for m in row["features"]["candidate_a"][::2]]
        a=[m["content"] for m in row["features"]["candidate_a"][1::2]]
        b=[m["content"] for m in row["features"]["candidate_b"][1::2]]
        for key,values in (("prompt",p),("response_a",a),("response_b",b)):
            for i in row["audit"]["null_turn_indices"][key]: values[i]=None
            for i in row["audit"]["blank_turn_indices"][key]: values[i]=""
        for mode,filename in (("E1","standard_paired.jsonl"),("E3","augmented_paired.jsonl")):
            result=self.engine.predict(p,a,b,mode,False)
            adapter=self.engine._adapter(resolve(mode))
            encoded=adapter.pipeline.encode(adapter.pipeline.tokenize(row),512)
            _,expected=paired_logits(adapter.model,[(row["audit"]["id"],encoded)],adapter.tokenizer,adapter.device)
            np.testing.assert_allclose(result.probabilities,expected[0],atol=1e-6)
            with (ROOT/"models/bias-evaluation"/filename).open(encoding="utf-8") as stream:
                cached=json.loads(next(stream))
            self.assertEqual(cached["id"],row["audit"]["id"])
            np.testing.assert_allclose(result.probabilities,cached["original"],atol=.005,rtol=0)
