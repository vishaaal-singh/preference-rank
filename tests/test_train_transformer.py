import unittest
from src.train_transformer import metrics

class TrainingTests(unittest.TestCase):
    def test_metrics(self):
        result=metrics([0,1,2], [[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]])
        self.assertEqual(result["accuracy"],1)
        self.assertEqual(result["macro_f1"],1)
    def test_bad_probabilities(self):
        with self.assertRaises(ValueError):
            metrics([0], [[.4,.4,.4]])

import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from src.train_transformer import update, checkpoint, restore

class FakeTokenizer:
    def pad(self, records, **kwargs):
        return {"input_ids":torch.tensor([r["input_ids"] for r in records]),
                "attention_mask":torch.tensor([r["attention_mask"] for r in records])}

class Example:
    def __init__(self,i):
        self.label=i%3
        self.i=i
    def model_inputs(self):
        return {"input_ids":[self.i%5+1],"attention_mask":[1],"labels":self.label}

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier=torch.nn.Linear(1,3)
    def forward(self,input_ids,attention_mask,labels):
        logits=self.classifier(input_ids.float())
        return SimpleNamespace(logits=logits,loss=torch.nn.functional.cross_entropy(logits,labels))

class UpdateTests(unittest.TestCase):
    def test_partial_accumulation_and_resume(self):
        import copy
        torch.manual_seed(42)
        a=Tiny()
        b=copy.deepcopy(a)
        def setup(m):
            opt=torch.optim.AdamW(m.parameters(),lr=.01)
            sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:1)
            return opt,sched,torch.amp.GradScaler("cuda",enabled=False)
        opt,sched,scaler=setup(a)
        other,other_sched,other_scaler=setup(b)
        batch=[Example(i) for i in range(3)]
        result=update(a,opt,sched,scaler,batch,FakeTokenizer(),torch.device("cpu"),2)
        update(b,other,other_sched,other_scaler,batch,FakeTokenizer(),torch.device("cpu"),3)
        self.assertEqual(result["examples"],3)
        self.assertEqual(sched.last_epoch,1)
        for x,y in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(x,y)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"resume.pt"
            checkpoint(path,a,opt,sched,scaler,{"next":1})
            self.assertEqual(restore(path,b,other,other_sched,other_scaler),{"next":1})
            for x,y in zip(a.parameters(),b.parameters()):
                torch.testing.assert_close(x,y)

