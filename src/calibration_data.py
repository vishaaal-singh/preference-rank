"""Verify the approved calibration split without reading the held-out dataset."""
import gzip
import hashlib
import json
from pathlib import Path

from .paired_bootstrap import prompt_group_key


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identities(rows):
    ids, groups = set(), set()
    for row in rows:
        identifier = row["audit"]["id"]
        if identifier in ids:
            raise ValueError("Duplicate source ID")
        ids.add(identifier)
        groups.add(prompt_group_key(row["audit"]["normalized_prompt"]))
        if type(row["target"]) is not int or row["target"] not in (0, 1, 2):
            raise ValueError("Invalid class label")
    return ids, groups


def rows_from(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def verify_isolation(train, development, calibration):
    groups = [identities(split) for split in (train, development, calibration)]
    for a,b in ((0,1),(0,2),(1,2)):
        if groups[a][0] & groups[b][0] or groups[a][1] & groups[b][1]:
            raise ValueError("Split overlap")
    return groups


def verify_reserved_split(directory):
    parent_file = directory / "manifest.json"
    validation_file = directory / "baseline_validation_manifest.json"
    parent = json.loads(parent_file.read_bytes())
    validation = json.loads(validation_file.read_bytes())
    assert file_sha256(parent_file) == validation["parent_manifest_sha256"]
    names = ("train.jsonl.gz", "development_validation.jsonl.gz", "calibration_validation.jsonl.gz")
    hashes = {names[0]: parent["output_sha256"][names[0]],
              **{name: validation["output_sha256"][name] for name in names[1:]}}
    for name, expected in hashes.items():
        assert file_sha256(directory / name) == expected
    groups = verify_isolation(*(rows_from(directory / name) for name in names))
    counts = [len(g[0]) for g in groups]
    assert counts == [45977,4022,1724]
    parent_assignment = {row["source_id"]:row for row in parent["assignments"]}
    child_assignment = {row["source_id"]:row for row in validation["assignments"]}
    assert groups[0][0] == {identifier for identifier,row in parent_assignment.items() if row["split"]=="train"}
    for index,split in ((1,"development_validation"),(2,"calibration_validation")):
        assert groups[index][0] == {identifier for identifier,row in child_assignment.items() if row["split"]==split}
        assert all(parent_assignment[identifier]["split"]=="validation" for identifier in groups[index][0])
    return {"split_counts":dict(zip(names,counts)), "group_counts":dict(zip(names,[len(g[1]) for g in groups])),
            "checksums":hashes,"parent_manifest_sha256":file_sha256(parent_file),
            "validation_manifest_sha256":file_sha256(validation_file),
            "id_overlap":0,"normalized_prompt_overlap":0,"held_out_accessed":False}
