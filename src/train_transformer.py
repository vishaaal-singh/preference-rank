"""One-epoch, standard DeBERTa cross-encoder training, with resumable updates."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from safetensors.torch import save_file

from .transformer_data import BalancedTokenizer, CLASS_NAMES, collate_examples, load_tokenizer, MODEL_REVISION
from .stage_deberta import digest
from .gpu_benchmark import verify_checkpoint, gpu_info


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def state_hash(model):
    sha = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        sha.update(name.encode())
        sha.update(str(value.dtype).encode())
        sha.update(str(tuple(value.shape)).encode())
        sha.update(value.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def load_cache(source, expected, pipeline, config, directory):
    if digest(source) != expected:
        raise ValueError("Split checksum mismatch")
    key = hashlib.sha256(json.dumps([expected, MODEL_REVISION, config["format_sha256"],
                                    config["max_length"]]).encode()).hexdigest()
    path = directory / (key + ".pt")
    directory.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    records = []
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        from itertools import islice
        while lines := list(islice(stream, 128)):
            rows = [json.loads(line) for line in lines]
            for row, sample in zip(rows, pipeline.tokenize_batch(rows)):
                records.append((row["audit"]["id"], pipeline.encode(sample, config["max_length"])))
    temp = path.with_suffix(".tmp")
    torch.save(records, temp)
    temp.replace(path)
    return records


def optimizer_for(model, config):
    decay, no_decay = [], []
    for name, value in model.named_parameters():
        (no_decay if name.endswith(".bias") or value.ndim < 2 else decay).append(value)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": config["weight_decay"]},
        {"params": no_decay, "weight_decay": 0.0}
    ], lr=config["learning_rate"], foreach=False)


def update(model, optimizer, scheduler, scaler, examples, tokenizer, device, microbatch):
    lr_used=optimizer.param_groups[0]["lr"]
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    tokens = 0
    for start in range(0, len(examples), microbatch):
        batch = collate_examples(examples[start:start + microbatch], tokenizer)
        tokens += int(batch["attention_mask"].sum())
        batch = {key: value.to(device) for key, value in batch.items()}
        count = len(batch["labels"])
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type=="cuda"):
            result = model(**batch)
        if not torch.isfinite(result.logits).all() or not torch.isfinite(result.loss):
            raise FloatingPointError("Nonfinite loss/logits")
        scaler.scale(result.loss * count / len(examples)).backward()
        loss_sum += float(result.loss.detach()) * count
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    skipped = scaler.get_scale() < before
    if not skipped:
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite gradient without skipped update")
        scheduler.step()
    return {"loss": loss_sum / len(examples), "gradient_norm": float(norm) if torch.isfinite(norm) else None,
            "lr": lr_used, "next_lr":scheduler.get_last_lr()[0], "skipped": skipped, "examples": len(examples), "tokens": tokens}


def metrics(labels, probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid probabilities")
    pred = p.argmax(1)
    matrix = np.zeros((3,3), dtype=int)
    np.add.at(matrix, (y,pred), 1)
    tp = matrix.diagonal()
    precision = np.divide(tp, matrix.sum(0), out=np.zeros(3), where=matrix.sum(0)!=0)
    recall = np.divide(tp, matrix.sum(1), out=np.zeros(3), where=matrix.sum(1)!=0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(3), where=precision+recall!=0)
    return {"log_loss": float(-np.log(np.clip(p[np.arange(len(y)),y], 1e-15, 1)).mean()),
            "accuracy": float((pred==y).mean()), "macro_f1": float(f1.mean()),
            "confusion": matrix.tolist(), "predicted_counts": matrix.sum(0).tolist(),
            "per_class": {CLASS_NAMES[i]: {"precision":float(precision[i]),"recall":float(recall[i]),"f1":float(f1[i])} for i in range(3)}}


def evaluate(model, records, tokenizer, device, output=None):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0,len(records),8):
            chunk = records[start:start+8]
            batch = collate_examples([x[1] for x in chunk], tokenizer)
            batch = {k:v.to(device) for k,v in batch.items()}
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
                logits = model(**batch).logits.float()
            for (identifier, example), logit, prob in zip(chunk, logits.cpu().tolist(), logits.softmax(-1).cpu().tolist()):
                predictions.append({"id":identifier,"label":example.label,"logits":logit,"probabilities":prob})
    result = metrics([x["label"] for x in predictions], [x["probabilities"] for x in predictions])
    if output:
        with output.open("w",encoding="utf-8") as stream:
            for row in predictions:
                stream.write(json.dumps(row)+"\n")
    model.train()
    return result


def checkpoint(path, model, optimizer, scheduler, scaler, progress):
    temp = path.with_suffix(".tmp")
    torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                "scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),"progress":progress,
                "rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "python_rng":random.getstate(),"numpy_rng":np.random.get_state()},temp)
    temp.replace(path)


def restore(path, model, optimizer, scheduler, scaler):
    state = torch.load(path,map_location="cpu",weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    return state["progress"]


def run(args):
    run_start=time.monotonic()
    config=json.loads(args.config.read_bytes())
    if config["format_sha256"] != digest(Path(__file__).with_name("transformer_data.py")):
        raise ValueError("Formatting source differs from approved config")
    verify_checkpoint(args.checkpoint)
    device=torch.device("cuda:0")
    if not torch.cuda.is_available() or config.get("gpu_name_contains","V100") not in torch.cuda.get_device_name(device):
        raise RuntimeError("This experiment requires the explicitly configured GPU")
    args.output.mkdir(parents=True,exist_ok=True)
    tokenizer=load_tokenizer(args.checkpoint)
    pipeline=BalancedTokenizer(tokenizer)
    train=load_cache(args.train,config["train_sha256"],pipeline,config,args.cache)
    dev=load_cache(args.dev,config["dev_sha256"],pipeline,config,args.cache)
    assert len(train)==45977 and len(dev)==4022
    seed_all(config["seed"])
    order=np.random.default_rng(config["seed"]).permutation(len(train)).tolist()
    total=math.ceil(len(train)/16)
    def initialize(steps):
        seed_all(config["seed"])
        model=AutoModelForSequenceClassification.from_pretrained(
            args.checkpoint,local_files_only=True,use_safetensors=True,num_labels=3,
            id2label=CLASS_NAMES,label2id={v:k for k,v in CLASS_NAMES.items()}).to(device)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad)==141897219
        opt=optimizer_for(model,config)
        sched=get_linear_schedule_with_warmup(opt, max(1,round(steps*.1)), steps)
        scaler=torch.amp.GradScaler("cuda",init_scale=128)
        return model,opt,sched,scaler
    resume=args.output/"resume.pt"
    if not resume.exists():
        model,opt,sched,scaler=initialize(2)
        initial=state_hash(model)
        smoke=[train[i][1] for i in order[:19]]
        first=update(model,opt,sched,scaler,smoke[:16],tokenizer,device,8)
        assert not first["skipped"]
        path=args.output/"smoke.pt"
        checkpoint(path,model,opt,sched,scaler,{"next":1})
        before=state_hash(model)
        assert restore(path,model,opt,sched,scaler)=={"next":1} and state_hash(model)==before
        second=update(model,opt,sched,scaler,smoke[16:],tokenizer,device,8)
        assert second["examples"]==3 and not second["skipped"] and state_hash(model)!=before
        evaluate(model,[train[i] for i in order[:19]],tokenizer,device)
        path.unlink()
        del model,opt,sched,scaler
        torch.cuda.empty_cache()
        model,opt,sched,scaler=initialize(total)
        assert state_hash(model)==initial
        save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},
                  args.output/"initial.safetensors")
        progress={"next":0,"updates":0,"skipped":0,"examples":0,"tokens":0,"history":[],"development":[],
                  "initial_state_sha256":initial,"seconds":0}
        print("GPU smoke passed; start standard epoch",flush=True)
    else:
        model,opt,sched,scaler=initialize(total)
        progress=restore(resume,model,opt,sched,scaler)
    torch.cuda.reset_peak_memory_stats(device)
    start=time.monotonic()
    marks={math.ceil(total*f) for f in (.25,.5,.75,1)}
    for i in range(progress["next"],total):
        examples=[train[j][1] for j in order[i*16:(i+1)*16]]
        result=update(model,opt,sched,scaler,examples,tokenizer,device,8)
        progress["history"].append(result)
        progress["next"]=i+1
        progress["updates"]+=not result["skipped"]
        progress["skipped"]+=result["skipped"]
        progress["examples"]+=result["examples"]
        progress["tokens"]+=result["tokens"]
        if (i+1)%100==0:
            print(i+1,result,flush=True)
        if i+1 in marks:
            dev_result=evaluate(model,dev,tokenizer,device,args.output/"development_predictions.jsonl" if i+1==total else None)
            progress["development"].append({"step":i+1,**dev_result})
            print("DEV",i+1,dev_result,flush=True)
            progress["seconds"]+=time.monotonic()-start
            checkpoint(resume,model,opt,sched,scaler,progress)
            start=time.monotonic()
    assert progress["examples"]==45977 and progress["next"]==2874
    model.save_pretrained(args.output/"final",safe_serialization=True)
    tokenizer.save_pretrained(args.output/"final")
    progress["gpu"]=gpu_info(device)
    progress["peak_allocated_gib"]=torch.cuda.max_memory_allocated(device)/2**30
    progress["peak_reserved_gib"]=torch.cuda.max_memory_reserved(device)/2**30
    import platform, transformers
    progress["versions"]={"python":platform.python_version(),"torch":torch.__version__,"transformers":transformers.__version__,"numpy":np.__version__}
    progress["sampler"]={"algorithm":"numpy.default_rng permutation","seed":config["seed"],"order_sha256":hashlib.sha256(json.dumps(order).encode()).hexdigest()}
    progress["config"]=config
    final_hash=state_hash(model)
    reloaded=AutoModelForSequenceClassification.from_pretrained(args.output/"final",local_files_only=True,use_safetensors=True)
    assert state_hash(reloaded)==final_hash
    progress["final_state_sha256"]=final_hash
    progress["final_checkpoint_bytes"]=(args.output/"final/model.safetensors").stat().st_size
    progress["wall_seconds_this_invocation"]=time.monotonic()-run_start
    progress["artifact_sha256"]={str(p.relative_to(args.output)):digest(p) for p in
        [args.output/"initial.safetensors",resume,args.output/"final/model.safetensors",args.output/"development_predictions.jsonl"]}
    progress["training_loss"]=sum(x["loss"]*x["examples"] for x in progress["history"])/progress["examples"]
    progress["examples_per_second"]=progress["examples"]/progress["seconds"]
    (args.output/"metrics.json").write_text(json.dumps(progress,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("config","checkpoint","train","dev","cache","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(parser.parse_args())
