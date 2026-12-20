"""Freeze and cache paired calibration predictions using the existing V100 pipeline."""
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
from .gpu_benchmark import gpu_info
from .stage_deberta import digest
from .train_transformer import load_cache, state_hash
from .transformer_data import BalancedTokenizer, load_tokenizer, collate_examples


def paired_logits(model, records, tokenizer, device, batch_size=8):
    model.eval()
    logits, probabilities = [], []
    with torch.inference_mode():
        for i in range(0,len(records),batch_size):
            batch=collate_examples([r[1] for r in records[i:i+batch_size]],tokenizer)
            inputs={k:v.to(device) for k,v in batch.items() if k!="labels"}
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
                output=model(**inputs).logits
            output=output.float()
            logits.append(output.cpu().numpy())
            probabilities.append(output.softmax(-1).cpu().numpy())
    return np.concatenate(logits),np.concatenate(probabilities)


def run(args):
    started=time.monotonic()
    config=json.loads(args.config.read_bytes())
    versions={"python":platform.python_version(),"torch":torch.__version__,"transformers":transformers.__version__,"numpy":np.__version__}
    assert versions==config["required_versions"]
    torch.set_num_threads(1)
    assert args.calibration.name=="calibration_validation.jsonl.gz"
    assert digest(args.calibration)==config["calibration_sha256"]
    assert digest(Path(__file__).with_name("transformer_data.py"))==config["format_sha256"]
    device=torch.device("cuda:0")
    assert "V100" in torch.cuda.get_device_name(device)
    args.output.mkdir(parents=True,exist_ok=False)
    tokenizer=load_tokenizer(args.checkpoint)
    pipeline=BalancedTokenizer(tokenizer)
    normal=load_cache(args.calibration,config["calibration_sha256"],pipeline,config,args.cache)
    swapped=load_swapped_cache(args.calibration,config["calibration_sha256"],pipeline,config,args.cache,normal)
    assert len(normal)==len(swapped)==1724
    metadata={"calibration_sha256":config["calibration_sha256"],"versions":versions,"gpu":gpu_info(device),"models":{}}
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
        assert state_hash(model)==before and not model.training
        path=args.output/(name+"_calibration.jsonl")
        with path.open("w",encoding="utf-8") as stream:
            for (identifier,a),(_,b),logit,reverse_logit,prob,reverse in zip(normal,swapped,z,w,p,q):
                stream.write(json.dumps({"id":identifier,"label":a.label,"swapped_label":b.label,
                                         "logits":logit.tolist(),"swapped_logits":reverse_logit.tolist(),
                                         "original":prob.tolist(),"swapped":reverse.tolist()})+"\n")
        metadata["models"][name]={"checkpoint_sha256":config["checkpoint_sha256"][name],
                                   "state_sha256":before,"prediction_sha256":digest(path)}
        del model
        torch.cuda.empty_cache()
    metadata["invocation_seconds"]=time.monotonic()-started
    (args.output/"metadata.json").write_text(json.dumps(metadata,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("config","checkpoint","standard","augmented","calibration","cache","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(parser.parse_args())
