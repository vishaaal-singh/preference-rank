"""Frozen configurations and artifact verification."""
from dataclasses import dataclass
from pathlib import Path

from ..calibration import load_temperatures
from ..calibration_data import file_sha256

TEMPERATURE_SHA256 = "e9440beb92898c2d1f66f043163334dfa31d0970ef0fda7e71e38e0e2ed6b57c"
CONFIG_SHA256 = "6608b90c9ce0ddbb5b3581737052ba47549351930f2a3a645495e835f03b8f23"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    artifact: str
    symmetric: bool


REGISTRY = {name: ModelSpec(name,family,artifact,symmetric) for name,family,artifact,symmetric in (
    ("M2","classical","m2",False), ("M3","classical","m3",False),
    ("M3 symmetric","classical","m3",True), ("E1","transformer","standard",False),
    ("E2","transformer","standard",True), ("E3","transformer","augmented",False),
    ("E4","transformer","augmented",True),
)}
ALIASES = {"lightweight":"M3 symmetric", "contextual":"E4"}


def resolve(mode):
    name=ALIASES.get(mode,mode)
    if name not in REGISTRY:
        raise ValueError(f"Unknown configuration {mode!r}. Valid modes: {tuple(ALIASES)} or {tuple(REGISTRY)}")
    return REGISTRY[name]


def require_hash(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Required frozen artifact is absent: {path}")
    if file_sha256(path)!=expected:
        raise ValueError(f"Frozen artifact checksum mismatch: {path.name}")
    return path


def frozen_artifacts(root):
    path=require_hash(root/"config/temperatures_v1.json",TEMPERATURE_SHA256)
    require_hash(root/"config/calibration_v1.json",CONFIG_SHA256)
    artifact=load_temperatures(path)
    for name,expected in artifact["source_sha256"].items():
        require_hash(root/"src"/name,expected)
    return artifact
