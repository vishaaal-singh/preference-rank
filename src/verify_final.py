"""Verify the frozen final-evaluation manifest and artifact hashes before inference."""
import argparse
import json
from pathlib import Path

from .calibration import CLASS_ORDER, load_temperatures
from .calibration_data import file_sha256
from .split_dataset import load_comparisons

TEMPERATURE_SHA256="e9440beb92898c2d1f66f043163334dfa31d0970ef0fda7e71e38e0e2ed6b57c"
CONFIG_SHA256="6608b90c9ce0ddbb5b3581737052ba47549351930f2a3a645495e835f03b8f23"
TEST_SHA256="2cbd5a14f1b3ad603562d15f59390f72ab0fbda8a75e7a7be0cb02f957d8e639"


def verify(root):
    temperature_path=root/"config/temperatures_v1.json"
    config_path=root/"config/calibration_v1.json"
    assert file_sha256(temperature_path)==TEMPERATURE_SHA256
    assert file_sha256(config_path)==CONFIG_SHA256
    artifact=load_temperatures(temperature_path)
    config=json.loads(config_path.read_bytes())
    assert artifact["configuration_sha256"]==CONFIG_SHA256
    assert config["class_order"]==list(CLASS_ORDER)==artifact["class_order"]
    names=("M2","M3","M3 symmetric","E1","E2","E3","E4")
    assert set(artifact["models"])==set(names)
    assert set(artifact["frozen_references"])=={"M0","M1"}
    for name,model in artifact["models"].items():
        symmetric=name in ("M3 symmetric","E2","E4")
        assert model["inference"]==("symmetric" if symmetric else "ordinary")
        assert model["input_kind"]==("probabilities" if symmetric else "logits")
        assert model["class_order"]==list(CLASS_ORDER)
        assert model["calibration_sha256"]==artifact["calibration_sha256"]==config["calibration_sha256"]
    for name,hash_ in artifact["source_sha256"].items():
        assert file_sha256(root/"src"/name)==hash_,name
    for name,hash_ in artifact["classical_artifacts"].items():
        assert file_sha256(root/"models/baseline"/name)==hash_,name
    assert file_sha256(root/"reports/baseline_metrics.json")==artifact["baseline_reference_sha256"]
    for name,base in (("E1","standard"),("E2","standard"),("E3","augmented"),("E4","augmented")):
        assert artifact["models"][name]["checkpoint_sha256"]==config["checkpoint_sha256"][base]
    for name,base in (("M2","m2_classifier.joblib"),("M3","m3_classifier.joblib"),("M3 symmetric","m3_classifier.joblib")):
        assert artifact["models"][name]["checkpoint_sha256"]==artifact["classical_artifacts"][base]
    directory=root/"data/splits"
    parent_file=directory/"manifest.json"; validation_file=directory/"baseline_validation_manifest.json"
    parent=json.loads(parent_file.read_bytes()); validation=json.loads(validation_file.read_bytes())
    assert file_sha256(parent_file)==validation["parent_manifest_sha256"]
    assert parent["output_sha256"]["test.jsonl.gz"]==TEST_SHA256
    expected={"train.jsonl.gz":parent["output_sha256"]["train.jsonl.gz"],
              "test.jsonl.gz":TEST_SHA256,**validation["output_sha256"]}
    sets={}
    parent_assign={r["source_id"]:r for r in parent["assignments"]}
    child_assign={r["source_id"]:r for r in validation["assignments"]}
    for filename,count,split in (("train.jsonl.gz",45977,"train"),("development_validation.jsonl.gz",4022,"development_validation"),
                                 ("calibration_validation.jsonl.gz",1724,"calibration_validation"),("test.jsonl.gz",5747,"test")):
        path=directory/filename
        assert file_sha256(path)==expected[filename],filename
        rows=load_comparisons(path)
        assert len(rows)==count
        assignment=parent_assign if split in ("train","test") else child_assign
        assert {r.source_id for r in rows}=={identifier for identifier,entry in assignment.items() if entry["split"]==split}
        assert all(parent_assign[r.source_id]["group_id"]==r.group for r in rows)
        sets[split]={"ids":{r.source_id for r in rows},"groups":{r.group for r in rows},
                     "fingerprints":{r.fingerprint for r in rows},"class_counts":[sum(r.target==k for r in rows) for k in range(3)]}
    for split,data in sets.items():
        if split=="test": continue
        for key in ("ids","groups","fingerprints"):
            assert not data[key]&sets["test"][key],(split,key)
    return {"temperature_sha256":TEMPERATURE_SHA256,"configuration_sha256":CONFIG_SHA256,
            "test_sha256":TEST_SHA256,"manifest_sha256":file_sha256(parent_file),
            "validation_manifest_sha256":file_sha256(validation_file),
            "splits":{name:{"rows":len(data["ids"]),"groups":len(data["groups"]),
                            "fingerprints":len(data["fingerprints"]),"class_counts":data["class_counts"]}
                      for name,data in sets.items()},
            "test_overlap":{"train":0,"development":0,"calibration":0},
            "verified_source_sha256":artifact["source_sha256"],
            "verified_classical_sha256":artifact["classical_artifacts"],
            "class_order":artifact["class_order"],"local_verification_passed":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(verify(args.root),indent=2)+"\n")
    print("Frozen local artifact, dataset and overlap checks passed")

