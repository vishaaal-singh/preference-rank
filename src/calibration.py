"""Positive scalar temperature scaling in float64 with stable NLL."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from .symmetric_inference import validate_probabilities

CLASS_ORDER = ("A wins","B wins","Tie")
PROBABILITY_FLOOR = 1e-15
LOG_TEMPERATURE_BOUNDS = (-8.0, 8.0)


def scores_from(values, kind):
    if kind == "probabilities":
        return np.log(np.maximum(validate_probabilities(values), PROBABILITY_FLOOR))
    if kind != "logits":
        raise ValueError("Expected logits or probabilities")
    scores = np.asarray(values, dtype=np.float64)
    if scores.shape[-1:] != (3,) or not np.isfinite(scores).all():
        raise ValueError("Expected finite three-class logits")
    return scores


def log_scaled_probabilities(scores, temperature):
    if not np.isscalar(temperature) or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be strictly positive and finite")
    scores = np.asarray(scores,dtype=np.float64)
    # Subtract the row maximum before division to avoid softmax overflow.
    shifted = (scores - scores.max(axis=-1,keepdims=True)) / temperature
    return shifted - logsumexp(shifted,axis=-1,keepdims=True)


def calibrate(values, temperature, kind="probabilities"):
    return validate_probabilities(np.exp(log_scaled_probabilities(scores_from(values,kind),temperature)))


def nll(scores, labels, temperature):
    log_p=log_scaled_probabilities(scores,temperature)
    return float(-log_p[np.arange(len(labels)),labels].mean())


def fit_temperature(values, labels, kind="probabilities"):
    scores=scores_from(values,kind)
    labels=np.asarray(labels)
    if scores.ndim!=2 or labels.shape!=(len(scores),) or labels.dtype.kind not in "iu" or not np.isin(labels,[0,1,2]).all():
        raise ValueError("Expected one integer class label per score row")
    if not len(labels):
        raise ValueError("Cannot fit on empty calibration data")
    identity=nll(scores,labels,1.)
    optimum=minimize_scalar(lambda log_t:nll(scores,labels,float(np.exp(log_t))),
                            bounds=LOG_TEMPERATURE_BOUNDS,method="bounded",options={"xatol":1e-11})
    fitted=float(np.exp(optimum.x))
    objective=nll(scores,labels,fitted)
    if not optimum.success or not np.isfinite(objective):
        raise RuntimeError("Temperature optimization failed: "+str(optimum.message))
    # Always retain the identity candidate if numerical optimization worsens NLL.
    selected_identity=objective>identity
    if selected_identity:
        fitted,objective=1.,identity
    assert objective<=identity+1e-12
    return {"temperature":fitted,"input_kind":kind,"identity_nll":identity,"fitted_nll":objective,
            "converged":bool(optimum.success),"optimizer_message":str(optimum.message),
            "iterations":int(optimum.nit),"function_evaluations":int(optimum.nfev),
            "identity_fallback":bool(selected_identity),"log_temperature_bounds":list(LOG_TEMPERATURE_BOUNDS),
            "near_bound":bool(min(abs(optimum.x-b) for b in LOG_TEMPERATURE_BOUNDS)<1e-5)}


def save_temperatures(path, artifact):
    path.write_text(json.dumps(artifact,indent=2)+"\n",encoding="utf-8")


def load_temperatures(path):
    result=json.loads(path.read_bytes())
    if result["class_order"]!=list(CLASS_ORDER):
        raise ValueError("Unexpected class order")
    for item in result["models"].values():
        t=item["temperature"]
        if not np.isfinite(t) or t<=0:
            raise ValueError("Invalid persisted temperature")
    return result
