"""Generate held-out classical predictions and execute the frozen array evaluation."""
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
from .calibration import calibrate, load_temperatures
from .calibration_data import rows_from, file_sha256
from .evaluate import predict_ordered
from .features import extract_documents, response_lengths, text_matrix, vectorize
from .final_evaluation import evaluate_frozen_arrays
from .symmetric_inference import symmetric_probabilities, validate_probabilities
from .train_baseline import text_and_numeric

TEST_SHA256="2cbd5a14f1b3ad603562d15f59390f72ab0fbda8a75e7a7be0cb02f957d8e639"
TEMPERATURE_SHA256="e9440beb92898c2d1f66f043163334dfa31d0970ef0fda7e71e38e0e2ed6b57c"


def load_test(path):
    assert path.name=="test.jsonl.gz" and file_sha256(path)==TEST_SHA256
    rows=list(rows_from(path))
    assert len(rows)==5747
    return rows


def benchmark(callback, starts):
    seconds=[]
    for i,start in enumerate(starts):
        clock=time.perf_counter()
        callback(int(start))
        elapsed=time.perf_counter()-clock
        if i>=5:
            seconds.append(elapsed)
    return {"median_ms":float(np.median(seconds)*1000),"p95_ms":float(np.quantile(seconds,.95)*1000),
            "examples_per_second":float(8*len(seconds)/sum(seconds)),"batch_size":8,"warmup":5,
            "timed_iterations":30}


def classical(args):
    rows=load_test(args.test)
    temperatures=load_temperatures(args.temperatures)
    assert file_sha256(args.temperatures)==TEMPERATURE_SHA256
    assert json.loads((args.artifacts/"integrity.json").read_bytes())["local_verification_passed"]
    for name,expected in temperatures["classical_artifacts"].items():
        assert file_sha256(args.classical/name)==expected
    vectorizer=joblib.load(args.classical/"vectorizer.joblib")
    scaler=joblib.load(args.classical/"scaler.joblib")
    reversed_rows=[swap_record(row) for row in rows]
    starts=np.random.default_rng(42).integers(0,len(rows)-8+1,35)
    results={"test_sha256":TEST_SHA256,"temperature_sha256":TEMPERATURE_SHA256,
             "model_artifacts":temperatures["classical_artifacts"],"models":{},
             "environment":{"python":platform.python_version(),"numpy":np.__version__,
                            "sklearn":sklearn.__version__,"scipy":scipy.__version__,
                            "processor":platform.processor(),"platform":platform.platform()}}
    begin=time.monotonic()
    for name in ("M2","M3"):
        model=joblib.load(args.classical/(name.lower()+"_classifier.joblib"))
        assert list(model.classes_)==[0,1,2]
        def predict(data):
            vectors=vectorize(vectorizer,[extract_documents(row) for row in data])
            matrix=text_matrix(*vectors) if name=="M2" else text_and_numeric(vectors,[response_lengths(row) for row in data],scaler)
            logits=np.asarray(model.decision_function(matrix),dtype=np.float64)
            probabilities=predict_ordered(model,matrix)
            assert np.allclose(calibrate(logits,1,"logits"),probabilities,atol=1e-12)
            return logits,probabilities
        z,p=predict(rows)
        w,q=predict(reversed_rows)
        path=args.artifacts/(name+"_test.npz")
        assert not path.exists()
        np.savez_compressed(path,logits=z,swapped_logits=w,original=p,swapped=q,
                            ids=[str(r["audit"]["id"]) for r in rows],
                            labels=[r["target"] for r in rows],
                            swapped_labels=[r["target"] for r in reversed_rows])
        measurements={}
        for variant in (name, "M3 symmetric") if name=="M3" else (name,):
            for calibrated in (False,True):
                def callback(start):
                    logits,prob=predict(rows[start:start+8])
                    if variant.endswith("symmetric"):
                        _,reverse=predict(reversed_rows[start:start+8])
                        prob=symmetric_probabilities(prob,reverse)
                        logits=prob
                    if calibrated:
                        calibrate(logits,temperatures["models"][variant]["temperature"],
                                  temperatures["models"][variant]["input_kind"])
                    return prob
                key=variant+(" calibrated" if calibrated else " uncalibrated")
                measurements[key]={**benchmark(callback,starts),"tokenization_included":True}
        results["models"][name]={"predictions_sha256":file_sha256(path),"latency":measurements}
    for name in ("M0","M1"):
        prior=np.array(temperatures["frozen_references"][name]["probabilities"])
        results["models"][name]={"latency":{name+" uncalibrated":{**benchmark(lambda _:np.tile(prior,(8,1)),starts),
                                                                 "tokenization_included":False}}}
    results["invocation_seconds"]=time.monotonic()-begin
    (args.artifacts/"classical_metadata.json").write_text(json.dumps(results,indent=2))


def read_transformer(path,rows,expected):
    assert file_sha256(path)==expected
    records=[json.loads(line) for line in path.read_text().splitlines()]
    assert len(records)==len(rows)
    for prediction,row in zip(records,rows):
        assert prediction["id"]==row["audit"]["id"] and prediction["label"]==row["target"]
        assert prediction["swapped_label"]==(1,0,2)[row["target"]]
    z,w,p,q=(np.asarray([r[k] for r in records],dtype=np.float64) for k in
             ("logits","swapped_logits","original","swapped"))
    assert np.allclose(calibrate(z,1,"logits"),validate_probabilities(p),atol=1e-6)
    assert np.allclose(calibrate(w,1,"logits"),validate_probabilities(q),atol=1e-6)
    return z,w,p,q


def evaluate(args):
    start=time.monotonic()
    rows=load_test(args.test)
    temperatures=load_temperatures(args.temperatures)
    assert file_sha256(args.temperatures)==TEMPERATURE_SHA256
    integrity=json.loads((args.artifacts/"integrity.json").read_bytes())
    assert integrity["local_verification_passed"] and integrity["test_sha256"]==TEST_SHA256
    classical=json.loads((args.artifacts/"classical_metadata.json").read_bytes())
    gpu=json.loads((args.artifacts/"metadata.json").read_bytes())
    assert classical["test_sha256"]==gpu["test_sha256"]==TEST_SHA256
    assert classical["temperature_sha256"]==gpu["temperature_sha256"]==TEMPERATURE_SHA256
    base={}
    labels=np.array([r["target"] for r in rows])
    for name in ("M2","M3"):
        path=args.artifacts/(name+"_test.npz")
        assert file_sha256(path)==classical["models"][name]["predictions_sha256"]
        with np.load(path) as saved:
            assert saved["ids"].tolist()==[str(r["audit"]["id"]) for r in rows]
            np.testing.assert_array_equal(saved["labels"],labels)
            np.testing.assert_array_equal(saved["swapped_labels"],np.array([1,0,2])[labels])
            base[name]=tuple(saved[k] for k in ("logits","swapped_logits","original","swapped"))
    for name,key in (("E1","standard"),("E3","augmented")):
        assert gpu["models"][key]["checkpoint_sha256"]==temperatures["models"][name]["checkpoint_sha256"]
        base[name]=read_transformer(args.artifacts/(key+"_test.jsonl"),rows,gpu["models"][key]["prediction_sha256"])
    result=evaluate_frozen_arrays(labels,[r["audit"]["normalized_prompt"] for r in rows],
                                  [response_lengths(r)[:2] for r in rows],base,temperatures)
    assert len(result["metrics"])==16
    timings={}
    for data in classical["models"].values():
        timings.update(data["latency"])
    starts=np.random.default_rng(42).integers(0,len(rows)-8+1,35)
    for name,parent in (("E1","standard"),("E2","standard"),("E3","augmented"),("E4","augmented")):
        symmetric=name in ("E2","E4")
        source="E1" if parent=="standard" else "E3"
        z,w,p,q=base[source]
        if symmetric:
            z=symmetric_probabilities(p,q)
        timings[name+" uncalibrated"]=gpu["models"][parent]["latency"]["symmetric" if symmetric else "ordinary"]
        timing=benchmark(lambda i:calibrate(z[i:i+8],temperatures["models"][name]["temperature"],
                                             temperatures["models"][name]["input_kind"]),starts)
        timings[name+" calibrated"]={"base_gpu_inference":timings[name+" uncalibrated"],
                                      "local_cpu_temperature_overhead":timing,"end_to_end_measured":False}
        a=result["metrics"][name+" uncalibrated"]
        b=result["metrics"][name+" calibrated"]
        if symmetric:
            assert a["max_tv"]<=1e-12 and b["max_tv"]<=1e-12
    result.update({"integrity":integrity,"classical_metadata":classical,"gpu_metadata":gpu,
                   "latency":timings,"temperature_sha256":TEMPERATURE_SHA256,
                   "test_sha256":TEST_SHA256,"groups":integrity["splits"]["test"]["groups"],
                   "cpu_evaluation_seconds":time.monotonic()-start,
                   "execution":json.loads((args.artifacts/"execution.json").read_bytes())})
    args.report.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("classical","evaluate"))
    for name in ("test","temperatures","classical","artifacts","report"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    {"classical":classical,"evaluate":evaluate}[args.phase](args)
