"""Development-only metrics for paired original/swapped preference predictions."""
import argparse
import gzip
import json
from pathlib import Path
import time
import platform

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import sklearn

from .augmentation import swap_record
from .features import extract_documents, response_lengths, vectorize
from .evaluate import predict_ordered
from .train_baseline import text_and_numeric
from .symmetric_inference import validate_probabilities, map_swapped, symmetric_probabilities
from .paired_bootstrap import paired_group_bootstrap, prompt_group_key
from .split_dataset import file_hash as digest


def loss_vector(y, p):
    return -np.log(np.clip(p[np.arange(len(y)),y], 1e-15, 1))


def class_rates(labels):
    return np.bincount(labels, minlength=3) / len(labels)


def predictive_metrics(y, p):
    p = validate_probabilities(p)
    predicted = p.argmax(axis=1)
    prec, rec, f1, support = precision_recall_fscore_support(y, predicted, labels=[0,1,2], zero_division=0)
    confidence = p.max(axis=1)
    correct = predicted == y
    bins = np.minimum((confidence*15).astype(int),14)
    ece = sum(mask.mean()*abs(correct[mask].mean()-confidence[mask].mean())
              for i in range(15) if (mask := bins == i).any())
    return {"count":len(y), "log_loss":float(loss_vector(y,p).mean()), "accuracy":float(correct.mean()),
            "macro_f1":float(f1.mean()), "all_classes_present":bool((support>0).all()),
            "per_class":{"precision":prec.tolist(),"recall":rec.tolist(),"f1":f1.tolist(),"support":support.tolist()},
            "confusion":confusion_matrix(y,predicted,labels=[0,1,2]).tolist(),
            "mean_probabilities":p.mean(axis=0).tolist(), "predicted_rates":class_rates(predicted).tolist(),
            "predicted_counts":np.bincount(predicted,minlength=3).tolist(),
            "brier":float(np.square(p-np.eye(3)[y]).sum(axis=1).mean()),"ece":float(ece),
            "entropy":float(-(p*np.log(np.clip(p,1e-15,1))).sum(axis=1).mean())}


def order_metrics(y, p, q):
    mapped = map_swapped(q)
    tv = .5*np.abs(p-mapped).sum(axis=1)
    consistent = p.argmax(1)==mapped.argmax(1)
    oriented_hard = p.argmax(1)==np.array([1,0,2])[q.argmax(1)]
    ties = ((p[:,0]==p[:,1]) & (p[:,0]>=p[:,2])) | ((q[:,0]==q[:,1]) & (q[:,0]>=q[:,2]))
    return {"swap_consistency":float(consistent.mean()),"oriented_hard_consistency":float(oriented_hard.mean()),
            "exact_ab_max_ties":int(ties.sum()), "mean_tv":float(tv.mean()),"median_tv":float(np.median(tv)),
            "p95_tv":float(np.quantile(tv,.95)),"max_tv":float(tv.max()),
            "position_a_effect":float((p[:,0]-q[:,1]).mean()),
            "both_candidates_first_slot_effect":float(((p[:,0]-q[:,1]+q[:,0]-p[:,1])/2).mean()),
            "class_probability_discrepancies":(p-mapped).mean(axis=0).tolist(),
            "by_true_class":{str(k):{"count":int((y==k).sum()),
                                    "position_a_effect":float((p[y==k,0]-q[y==k,1]).mean()),
                                    "mean_tv":float(tv[y==k].mean()),
                                    "swap_consistency":float(consistent[y==k].mean())}
                             for k in range(3) if (y==k).any()}}


def verbosity(y,p,q,lengths):
    a,b = lengths[:,0],lengths[:,1]
    d = np.log((a+1)/(b+1))
    masks = [d < -1, (d>=-1)&(d<-.25), (d>=-.25)&(d<=.25), (d>.25)&(d<=1), d>1]
    summaries = []
    for label,mask in zip(("< -1","[-1, -0.25)","[-0.25, 0.25]","(0.25, 1]","> 1"),masks):
        if not mask.any():
            summaries.append({"bin":label,"count":0})
            continue
        summaries.append({"bin":label,"count":int(mask.sum()),"human_rates":class_rates(y[mask]).tolist(),
                          **predictive_metrics(y[mask],p[mask]), **order_metrics(y[mask],p[mask],q[mask])})
    unequal = a!=b
    decisive = unequal & (y!=2)
    longer = np.where(a>b,0,1)
    pred = p.argmax(1)
    own = unequal & (pred!=2)
    human = float((y[decisive]==longer[decisive]).mean())
    model = float((pred[decisive]==longer[decisive]).mean())
    probability = p[np.arange(len(y)),longer]
    return {"bins":summaries,"unequal_count":int(unequal.sum()),"human_decisive_unequal_count":int(decisive.sum()),
            "human_longer_win_rate":human,"model_longer_win_same_subset":model,
            "model_minus_human_rate":model-human,"own_decisive_unequal_count":int(own.sum()),
            "model_longer_win_own_decisive":float((pred[own]==longer[own]).mean()) if own.any() else None,
            "mean_longer_probability_unequal":float(probability[unequal].mean()),
            "mean_longer_probability_human_decisive":float(probability[decisive].mean())}


def read_paired(path, rows):
    values = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(values)==len(rows)
    for value,row in zip(values,rows):
        assert value["id"]==row["audit"]["id"] and value["label"]==row["target"]
        assert value["swapped_label"]==(1,0,2)[row["target"]]
    return validate_probabilities([r["original"] for r in values]),validate_probabilities([r["swapped"] for r in values])


def classical_pair(rows, modeldir):
    import joblib
    vectorizer = joblib.load(modeldir/"vectorizer.joblib")
    scaler = joblib.load(modeldir/"scaler.joblib")
    model = joblib.load(modeldir/"m3_classifier.joblib")
    def predict(records):
        vectors = vectorize(vectorizer,[extract_documents(r) for r in records])
        return predict_ordered(model,text_and_numeric(vectors,[response_lengths(r) for r in records],scaler))
    reversed_rows = [swap_record(r) for r in rows]
    p,q = predict(rows),predict(reversed_rows)
    starts = np.random.default_rng(42).integers(0,len(rows)-8+1,35)
    latency = {}
    for name in ("ordinary","symmetric"):
        times=[]
        for i,start in enumerate(starts):
            begin=time.perf_counter()
            a=predict(rows[start:start+8])
            if name=="symmetric":
                symmetric_probabilities(a,predict(reversed_rows[start:start+8]))
            if i>=5:
                times.append(time.perf_counter()-begin)
        latency[name]={"median_ms":float(np.median(times)*1000),"p95_ms":float(np.quantile(times,.95)*1000),
                       "examples_per_second":float(8*len(times)/sum(times)),"batch_size":8,"warmup":5,
                       "timed_iterations":30,"tokenization_included":True,
                       "environment":{"python":platform.python_version(),"sklearn":sklearn.__version__,"numpy":np.__version__,
                                      "hardware":platform.processor()}}
    return p,q,latency


def run(args):
    with gzip.open(args.dev,"rt",encoding="utf-8") as stream:
        rows=[json.loads(line) for line in stream]
    assert len(rows)==4022
    assert digest(args.dev)=="402958f8c0b79b0aad83ac2b07cab5105edc6b8dade266b691e392b98272e8bc"
    y=np.array([r["target"] for r in rows])
    lengths=np.array([response_lengths(r)[:2] for r in rows])
    groups=[prompt_group_key(r["audit"]["normalized_prompt"]) for r in rows]
    latency=json.loads((args.artifacts/"latency.json").read_bytes())
    pairs={}
    for label,name in (("E1","standard"),("E3","augmented")):
        path=args.artifacts/(name+"_paired.jsonl")
        assert digest(path)==latency[name]["paired_sha256"]
        pairs[label]=read_paired(path,rows)
    cached=args.artifacts/"m3_paired.npz"
    if cached.exists():
        metadata=json.loads((args.artifacts/"m3_latency.json").read_bytes())
        assert metadata["development_sha256"]==digest(args.dev)
        assert metadata["classifier_sha256"]==digest(args.classical/"m3_classifier.joblib")
        assert metadata["paired_sha256"]==digest(cached)
        assert metadata["vectorizer_sha256"]==digest(args.classical/"vectorizer.joblib")
        assert metadata["scaler_sha256"]==digest(args.classical/"scaler.joblib")
        with np.load(cached) as arrays:
            m3p,m3q=validate_probabilities(arrays["p"]),validate_probabilities(arrays["q"])
        m3time=metadata["latency"]
    else:
        m3p,m3q,m3time=classical_pair(rows,args.classical)
    pairs["M3"]=m3p,m3q
    for original,symmetric in (("E1","E2"),("E3","E4"),("M3","M3 symmetric")):
        p,q=pairs[original]
        pairs[symmetric]=symmetric_probabilities(p,q),symmetric_probabilities(q,p)
    configs={}
    for name,(p,q) in pairs.items():
        configs[name]={**predictive_metrics(y,p), **order_metrics(y,p,q),
                       "verbosity":verbosity(y,p,q,lengths)}
        if name.startswith("E"):
            configs[name]["latency"]=latency["standard" if name in ("E1","E2") else "augmented"]["latency"][
                "symmetric" if name in ("E2","E4") else "ordinary"]
        else:
            configs[name]["latency"]=m3time["symmetric" if name.endswith("symmetric") else "ordinary"]
    comparisons={}
    for first,second in (("E3","E1"),("E2","E1"),("E4","E3"),("E4","E1"),("E4","M3")):
        p,q=pairs[first]; a,b=pairs[second]
        comparisons[first+" minus "+second]={
            "log_loss":paired_group_bootstrap(loss_vector(y,p)-loss_vector(y,a),groups),
            "tv":paired_group_bootstrap(.5*np.abs(p-map_swapped(q)).sum(1)-.5*np.abs(a-map_swapped(b)).sum(1),groups)}
    result={"classical_artifacts":metadata if cached.exists() else None,"configurations":configs,"comparisons":comparisons,"latency_environment":latency,
            "development_sha256":digest(args.dev),"group_count":len(set(groups)),
            "ece_bins":15,"brier_definition":"mean sum of squared probability errors across three classes",
            "bootstrap_seed":271828,"bootstrap_replicates":2000}
    args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("dev","artifacts","classical","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    run(parser.parse_args())





