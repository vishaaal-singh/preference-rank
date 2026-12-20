"""Inference-only evaluation on the approved frozen held-out comparisons."""
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForSequenceClassification

from .augmentation import load_swapped_cache
from .calibration_gpu import paired_logits
from .gpu_benchmark import gpu_info
from .paired_inference import latency
from .stage_deberta import digest
from .train_transformer import load_cache, state_hash
from .transformer_data import BalancedTokenizer, load_tokenizer


def run(args):
    begin=time.monotonic()
    config=json.loads(args.config.read_bytes())
    temperatures=json.loads(args.temperatures.read_bytes())
    assert digest(args.config)==temperatures["configuration_sha256"]
    assert digest(args.temperatures)=="e9440beb92898c2d1f66f043163334dfa31d0970ef0fda7e71e38e0e2ed6b57c"
    for name in ("transformer_data.py","augmentation.py","calibration_gpu.py","paired_inference.py","symmetric_inference.py"):
        assert digest(Path(__file__).with_name(name))==temperatures["source_sha256"][name],name
    versions={"python":platform.python_version(),"torch":torch.__version__,
              "transformers":transformers.__version__,"numpy":np.__version__}
    assert versions==config["required_versions"]
    expected="2cbd5a14f1b3ad603562d15f59390f72ab0fbda8a75e7a7be0cb02f957d8e639"
    assert args.test.name=="test.jsonl.gz" and digest(args.test)==expected
    torch.set_num_threads(1)
    device=torch.device("cuda:0")
    assert "V100" in torch.cuda.get_device_name(device)
    args.output.mkdir(parents=True,exist_ok=False)
    tokenizer=load_tokenizer(args.checkpoint)
    pipeline=BalancedTokenizer(tokenizer)
    normal=load_cache(args.test,expected,pipeline,config,args.cache)
    swapped=load_swapped_cache(args.test,expected,pipeline,config,args.cache,normal)
    assert len(normal)==len(swapped)==5747
    metadata={"test_sha256":expected,"temperature_sha256":digest(args.temperatures),
              "versions":versions,"gpu":gpu_info(device),"models":{}}
    for name,directory in (("standard",args.standard),("augmented",args.augmented)):
        assert digest(directory/"final/model.safetensors")==config["checkpoint_sha256"][name]
        model=AutoModelForSequenceClassification.from_pretrained(directory/"final",local_files_only=True,use_safetensors=True).to(device)
        before=state_hash(model)
        assert before==config["state_sha256"][name]
        assert model.config.id2label=={0:"A wins",1:"B wins",2:"Tie"}
        z,p=paired_logits(model,normal,tokenizer,device)
        w,q=paired_logits(model,swapped,tokenizer,device)
        assert np.isfinite(z).all() and np.isfinite(w).all()
        assert np.isfinite(p).all() and np.isfinite(q).all()
        assert np.allclose(p.sum(1),1,atol=1e-6) and np.allclose(q.sum(1),1,atol=1e-6)
        measurement=latency(model,normal,swapped,tokenizer,device,batch=8,warmup=5,timed=30)
        assert state_hash(model)==before and not model.training
        path=args.output/(name+"_test.jsonl")
        with path.open("w",encoding="utf-8") as stream:
            for (identifier,a),(_,b),logit,reverse_logit,prob,reverse in zip(normal,swapped,z,w,p,q):
                stream.write(json.dumps({"id":identifier,"label":a.label,"swapped_label":b.label,
                                         "logits":logit.tolist(),"swapped_logits":reverse_logit.tolist(),
                                         "original":prob.tolist(),"swapped":reverse.tolist()})+"\n")
        metadata["models"][name]={"checkpoint_sha256":config["checkpoint_sha256"][name],
                                  "state_sha256":before,"prediction_sha256":digest(path),"latency":measurement}
        print(name,"paired inference complete",flush=True)
        del model
        torch.cuda.empty_cache()
    metadata["invocation_seconds"]=time.monotonic()-begin
    (args.output/"metadata.json").write_text(json.dumps(metadata,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("config","temperatures","checkpoint","standard","augmented","test","cache","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(parser.parse_args())
