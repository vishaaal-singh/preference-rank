"""Fit temperatures exclusively on the verified reserved calibration predictions."""
import argparse
import json
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import scipy
import sklearn

from .augmentation import swap_record
from .bias_evaluation import predictive_metrics, order_metrics
from .calibration import CLASS_ORDER, calibrate, fit_temperature, scores_from, nll, save_temperatures, load_temperatures
from .calibration_data import file_sha256, rows_from
from .features import extract_documents, response_lengths, vectorize, text_matrix
from .evaluate import predict_ordered
from .symmetric_inference import map_swapped, symmetric_probabilities, validate_probabilities
from .train_baseline import text_and_numeric


def classical_predictions(rows, modeldir):
    reversed_rows=[swap_record(r) for r in rows]
    vectorizer=joblib.load(modeldir/"vectorizer.joblib")
    scaler=joblib.load(modeldir/"scaler.joblib")
    arrays={}
    for name in ("M2","M3"):
        model=joblib.load(modeldir/(name.lower()+"_classifier.joblib"))
        assert list(model.classes_)==[0,1,2]
        outputs=[]
        for data in (rows,reversed_rows):
            vectors=vectorize(vectorizer,[extract_documents(r) for r in data])
            matrix=text_matrix(*vectors) if name=="M2" else text_and_numeric(vectors,[response_lengths(r) for r in data],scaler)
            logits=np.asarray(model.decision_function(matrix),dtype=np.float64)
            probs=predict_ordered(model,matrix)
            assert np.allclose(calibrate(logits,1,"logits"),probs,atol=1e-12)
            outputs.append((logits,probs))
        arrays[name]=(outputs[0][0],outputs[1][0],outputs[0][1],outputs[1][1])
    artifacts={name:file_sha256(modeldir/name) for name in
               ("vectorizer.joblib","scaler.joblib","m2_classifier.joblib","m3_classifier.joblib")}
    return arrays,artifacts


def cache_classical(rows, modeldir, artifacts, calibration_sha):
    manifest=artifacts/"classical_metadata.json"
    if manifest.exists():
        metadata=json.loads(manifest.read_bytes())
        assert metadata["calibration_sha256"]==calibration_sha
        for key,checksum in metadata["model_artifacts"].items():
            assert file_sha256(modeldir/key)==checksum
        arrays={}
        for name,checksum in metadata["predictions"].items():
            path=artifacts/(name+"_calibration.npz")
            assert file_sha256(path)==checksum
            with np.load(path) as saved:
                assert saved["ids"].tolist()==[str(r["audit"]["id"]) for r in rows]
                assert saved["labels"].tolist()==[r["target"] for r in rows]
                arrays[name]=tuple(saved[k] for k in ("logits","swapped_logits","original","swapped"))
        return arrays,metadata["model_artifacts"]
    arrays, hashes=classical_predictions(rows,modeldir)
    predictions={}
    for name,values in arrays.items():
        path=artifacts/(name+"_calibration.npz")
        np.savez_compressed(path,logits=values[0],swapped_logits=values[1],original=values[2],swapped=values[3],ids=[str(r["audit"]["id"]) for r in rows],labels=[r["target"] for r in rows])
        predictions[name]=file_sha256(path)
    manifest.write_text(json.dumps({"calibration_sha256":calibration_sha,"model_artifacts":hashes,"predictions":predictions},indent=2))
    return arrays,hashes

def load_transformer_predictions(artifacts,rows,metadata):
    results={}
    for model,name in (("standard","E1"),("augmented","E3")):
        path=artifacts/(model+"_calibration.jsonl")
        assert file_sha256(path)==metadata["models"][model]["prediction_sha256"]
        predictions=[json.loads(line) for line in path.read_text().splitlines()]
        assert len(predictions)==len(rows)
        for p,row in zip(predictions,rows):
            assert p["id"]==row["audit"]["id"] and p["label"]==row["target"]
            assert p["swapped_label"]==(1,0,2)[row["target"]]
        arrays=tuple(np.asarray([p[k] for p in predictions],dtype=np.float64) for k in
                     ("logits","swapped_logits","original","swapped"))
        z,w,p,q=arrays
        assert np.allclose(calibrate(z,1,"logits"),validate_probabilities(p),atol=1e-6)
        assert np.allclose(calibrate(w,1,"logits"),validate_probabilities(q),atol=1e-6)
        results[name]=arrays
    return results


def reliability(y,p,bins=15):
    p=validate_probabilities(p)
    confidence=p.max(axis=1)
    correct=p.argmax(axis=1)==y
    indices=np.minimum((confidence*bins).astype(int),bins-1)
    result=[]
    for k in range(bins):
        mask=indices==k
        result.append({"lower":k/bins,"upper":(k+1)/bins,"count":int(mask.sum()),
                       "mean_confidence":float(confidence[mask].mean()) if mask.any() else None,
                       "empirical_accuracy":float(correct[mask].mean()) if mask.any() else None})
    filled=[b for b in result if b["count"]]
    gaps=[abs(b["mean_confidence"]-b["empirical_accuracy"]) for b in filled]
    return {"bins":result,"ece":float(sum(b["count"]*gap/len(y) for b,gap in zip(filled,gaps))),
            "mce":float(max(gaps)),"mean_confidence":float(confidence.mean())}


def metrics(y,p,q):
    result=predictive_metrics(y,p)
    r=reliability(y,p)
    assert abs(result["ece"]-r["ece"])<1e-12
    return {**result,**r,**order_metrics(y,p,q)}


def run(args):
    started=time.monotonic()
    assert args.calibration.name=="calibration_validation.jsonl.gz"
    config=json.loads(args.config.read_bytes())
    assert file_sha256(args.calibration)==config["calibration_sha256"]
    rows=list(rows_from(args.calibration))
    assert len(rows)==1724
    labels=np.array([row["target"] for row in rows],dtype=int)
    isolation=json.loads((args.artifacts/"isolation.json").read_bytes())
    assert isolation["id_overlap"]==isolation["normalized_prompt_overlap"]==0
    assert isolation["checksums"][args.calibration.name]==config["calibration_sha256"]
    metadata=json.loads((args.artifacts/"metadata.json").read_bytes())
    assert metadata["calibration_sha256"]==config["calibration_sha256"]
    classical,classic_hashes=cache_classical(rows,args.classical,args.artifacts,config["calibration_sha256"])
    paired={**classical,**load_transformer_predictions(args.artifacts,rows,metadata)}
    results={}
    artifact={"version":1,"class_order":list(CLASS_ORDER),"calibration_sha256":config["calibration_sha256"],
              "probability_floor":1e-15,"models":{},"frozen_references":{},
              "configuration_sha256":file_sha256(args.config),"classical_artifacts":classic_hashes,
              "baseline_reference_sha256":file_sha256(args.baseline),
              "source_sha256":{name:file_sha256(Path(__file__).with_name(name)) for name in ("features.py","preprocessing.py","transformer_data.py","augmentation.py","symmetric_inference.py","calibration.py","calibration_gpu.py","final_evaluation.py","paired_inference.py","fit_calibration.py","calibration_data.py","bias_evaluation.py","paired_bootstrap.py")}}
    for name in ["M2","M3","M3 symmetric","E1","E2","E3","E4"]:
        base={"M3 symmetric":"M3","E2":"E1","E4":"E3"}.get(name,name)
        z,w,p,q=paired[base]
        symmetrical=name!=base
        if symmetrical:
            p,q=symmetric_probabilities(p,q),symmetric_probabilities(q,p)
            z,w=p,q
        kind="probabilities" if symmetrical else "logits"
        fitted=fit_temperature(z,labels,kind)
        t=fitted["temperature"]
        after=calibrate(z,t,kind)
        reversed_after=calibrate(w,t,kind)
        if symmetrical:
            assert np.allclose(after,map_swapped(reversed_after),atol=1e-12,rtol=0)
        ordinary_identity=calibrate(z,1,kind)
        assert np.allclose(ordinary_identity,p,atol=1e-6,rtol=0)
        before_metrics=metrics(labels,p,q)
        after_metrics=metrics(labels,after,reversed_after)
        changed=(p.argmax(1)!=after.argmax(1))
        values=np.sort(p,axis=1)
        near_ties=(values[:,-1]-values[:,-2])<=1e-6
        assert not (changed & ~near_ties).any()
        assert after_metrics["log_loss"]<=before_metrics["log_loss"]+1e-6
        source=(classic_hashes[base.lower()+"_classifier.joblib"] if base.startswith("M")
                else metadata["models"]["standard" if base=="E1" else "augmented"]["checkpoint_sha256"])
        artifact["models"][name]={**fitted,"checkpoint_sha256":source,"inference":"symmetric" if symmetrical else "ordinary",
                                  "class_order":list(CLASS_ORDER),"calibration_sha256":config["calibration_sha256"]}
        if base.startswith("M"):
            artifact["models"][name]["feature_artifact_sha256"]={k:v for k,v in classic_hashes.items()
                                                                    if k in ("vectorizer.joblib","scaler.joblib") and (base=="M3" or k!="scaler.joblib")}
        grid=np.geomspace(.15,5,120)
        scores=scores_from(z,kind)
        results[name]={"before":before_metrics,"after":after_metrics,"fit":fitted,
                       "argmax_changes":int(changed.sum()),"near_tie_changes":int((changed&near_ties).sum()),
                       "identity_max_delta":float(np.max(np.abs(ordinary_identity-p))),
                       "objective_curve":{"temperatures":grid.tolist(),"nll":[nll(scores,labels,float(t)) for t in grid]},
                       "confidence_histogram":{"edges":np.linspace(0,1,21).tolist(),
                           "before":np.histogram(p.max(1),bins=np.linspace(0,1,21))[0].tolist(),
                           "after":np.histogram(after.max(1),bins=np.linspace(0,1,21))[0].tolist()}}
    baseline=json.loads(args.baseline.read_bytes())
    priors=np.asarray(baseline["train_priors"],dtype=np.float64)
    for name,prior in (("M0",np.full(3,1/3)),("M1",priors)):
        p=np.broadcast_to(prior,(len(labels),3))
        artifact["frozen_references"][name]={"probabilities":prior.tolist(),"temperature":1.0}
        result=metrics(labels,p,p)
        results[name]={"before":result,"after":result,"fit":None,
                       "argmax_changes":0,"identity_max_delta":0.}
    save_temperatures(args.temperatures,artifact)
    assert load_temperatures(args.temperatures)==artifact
    aggregate={"calibration_data":isolation,"label_counts":np.bincount(labels,minlength=3).tolist(),
               "models":results,"artifacts":artifact,"gpu_inference":metadata,
               "cpu_versions":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,
                               "sklearn":sklearn.__version__},"cpu_seconds":time.monotonic()-started,
               "temperatures_sha256":file_sha256(args.temperatures)}
    args.report.write_text(json.dumps(aggregate,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("calibration","config","artifacts","classical","baseline","temperatures","report"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(parser.parse_args())




