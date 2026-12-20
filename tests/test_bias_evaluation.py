import unittest

import numpy as np
import torch
from types import SimpleNamespace

from src.paired_bootstrap import paired_group_bootstrap, prompt_group_key
from src.bias_evaluation import predictive_metrics, order_metrics, verbosity
from src.paired_inference import predict_batch
from src.symmetric_inference import symmetric_probabilities, map_swapped


class FakeExample:
    def __init__(self, ids, label=0):
        self.ids, self.label = ids, label

    def model_inputs(self):
        return {"input_ids":list(self.ids), "attention_mask":[1]*len(self.ids), "labels":self.label}


class FakeTokenizer:
    def pad(self, records, **kwargs):
        size=max(len(r["input_ids"]) for r in records)
        return {key:torch.tensor([r[key]+[0]*(size-len(r[key])) for r in records])
                for key in ("input_ids","attention_mask")}


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear=torch.nn.Linear(2,3)
        self.dropout=torch.nn.Dropout(.8)

    def forward(self,input_ids,attention_mask):
        x=input_ids.float()*attention_mask
        summary=torch.stack((x.sum(1),x[:,0]),dim=1)
        return SimpleNamespace(logits=self.linear(self.dropout(summary)))


class PairedEvaluationTests(unittest.TestCase):
    def test_inference_eval_mode_batch_agreement_and_state(self):
        model=FakeModel()
        weight={k:v.clone() for k,v in model.state_dict().items()}
        examples=[FakeExample([1,2,3]),FakeExample([2,1],1)]
        reverse=[FakeExample([3,2,1],1),FakeExample([1,2])]
        device=torch.device("cpu")
        tokenizer=FakeTokenizer()
        p=predict_batch(model,examples,tokenizer,device)
        q=predict_batch(model,reverse,tokenizer,device)
        for i,example in enumerate(examples):
            np.testing.assert_allclose(p[i],predict_batch(model,[example],tokenizer,device)[0],atol=1e-6)
        np.testing.assert_allclose(symmetric_probabilities(p,q),map_swapped(symmetric_probabilities(q,p)))
        self.assertFalse(model.training)
        for k,v in model.state_dict().items():
            torch.testing.assert_close(v,weight[k])

    def test_order_metrics_and_tie_edge(self):
        p=np.array([[.6,.25,.15],[.4,.4,.2],[.2,.2,.6]])
        q=np.array([[.35,.5,.15],[.4,.4,.2],[.2,.2,.6]])
        y=np.array([0,1,2])
        a,b=symmetric_probabilities(p,q),symmetric_probabilities(q,p)
        order=order_metrics(y,a,b)
        self.assertAlmostEqual(order["mean_tv"],0)
        self.assertEqual(order["swap_consistency"],1)
        self.assertLess(order["oriented_hard_consistency"],1)
        self.assertAlmostEqual(predictive_metrics(y,p)["brier"],np.square(p-np.eye(3)[y]).sum(1).mean())
        v=verbosity(y,p,q,np.array([[10,1],[2,20],[4,4]]))
        self.assertEqual(v["human_decisive_unequal_count"],2)
        self.assertEqual(sum(b["count"] for b in v["bins"]),3)

    def test_group_bootstrap_pairs_and_reproducibility(self):
        a=paired_group_bootstrap([1.,1.,-1.],["a","a","b"],replicates=200,seed=3)
        b=paired_group_bootstrap([1.,1.,-1.],["a","a","b"],replicates=200,seed=3)
        self.assertEqual(a,b)
        self.assertAlmostEqual(a["difference"],1/3)
        self.assertEqual(a["groups"],2)
        self.assertEqual(paired_group_bootstrap([0.,0.],["a","b"])["ci95"],[0.,0.])

    def test_multiturn_prompt_group_keys(self):
        groups = [prompt_group_key(p) for p in [['a','b'], ['a','b'], ['a b']]]
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])
        self.assertEqual(paired_group_bootstrap([1.,2.,3.], groups, replicates=10)['groups'], 2)

