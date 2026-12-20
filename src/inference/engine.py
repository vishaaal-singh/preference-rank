"""Thread-safe reusable single-comparison inference engine."""
from pathlib import Path
from threading import RLock
import time

import numpy as np

from ..augmentation import swap_record
from ..calibration import calibrate
from ..symmetric_inference import map_swapped, symmetric_probabilities, validate_probabilities
from .adapters import ClassicalAdapter, TransformerAdapter
from .registry import frozen_artifacts, resolve
from .schemas import PredictionRequest, PredictionResult, preference


def resolve_device(device):
    if device not in ("auto","cpu","cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if device=="cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        if device=="cuda":
            raise RuntimeError("PyTorch/CUDA is not available")
        return "cpu"
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return "cuda" if torch.cuda.is_available() else "cpu"


class PreferenceRankEngine:
    def __init__(self, root=None, device="auto"):
        self.root=Path(root) if root else Path(__file__).resolve().parents[2]
        self.device=resolve_device(device)
        self.artifact=frozen_artifacts(self.root)
        self._models={}
        self._shared={}
        self.loading_seconds={}
        self._lock=RLock()

    def _adapter(self,spec):
        key=spec.artifact
        if key not in self._models:
            start=time.perf_counter()
            if spec.family=="classical":
                model=ClassicalAdapter(self.root,spec,self.artifact,self._shared)
            else:
                model=TransformerAdapter(self.root,spec,self.artifact,self.device)
            self._models[key]=model
            self.loading_seconds[key]=time.perf_counter()-start
        return self._models[key]

    def predict(self,prompt,response_a,response_b,mode="lightweight",calibrated=True,include_pair=False):
        start=time.perf_counter()
        if type(calibrated) is not bool or type(include_pair) is not bool:
            raise ValueError("calibrated and include_pair must be booleans")
        spec=resolve(mode)
        record=PredictionRequest(prompt,response_a,response_b).record()
        paired=spec.symmetric or include_pair
        records=[record,swap_record(record)] if paired else [record]
        with self._lock:
            z,p,truncation=self._adapter(spec).predict(records)
        p=validate_probabilities(p)
        raw=p[0]
        reverse=map_swapped(p[1]) if paired else None
        raw_tv=float(.5*np.abs(raw-reverse).sum()) if paired else None
        if spec.symmetric:
            values=symmetric_probabilities(raw,p[1])
            reverse_values=symmetric_probabilities(p[1],raw)
            kind="probabilities"
        else:
            values=z[0] if calibrated else raw
            reverse_values=(z[1] if calibrated else p[1]) if paired else None
            kind="logits"
        temperature=self.artifact["models"][spec.name]["temperature"] if calibrated else None
        final=calibrate(values,temperature,kind) if calibrated else validate_probabilities(values)
        final_reverse=(calibrate(reverse_values,temperature,kind) if calibrated else validate_probabilities(reverse_values)) if paired else None
        final_tv=float(.5*np.abs(final-map_swapped(final_reverse)).sum()) if paired else None
        predicted,maxima=preference(final)
        entropy=float(-np.sum(final*np.log(np.maximum(final,1e-300))))
        return PredictionResult(spec.name,tuple(map(float,final)),predicted,maxima,float(final.max()),entropy,
                                calibrated,temperature,spec.symmetric,
                                tuple(map(float,raw)) if include_pair else None,
                                tuple(map(float,reverse)) if include_pair else None,
                                raw_tv,final_tv,truncation,(time.perf_counter()-start)*1000,
                                "cpu" if spec.family=="classical" else self.device)
