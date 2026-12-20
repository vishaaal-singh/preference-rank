"""Frozen metric engine for the eventual held-out evaluation.

This module accepts already-generated arrays. It deliberately has no dataset
loader or executable entry point; the reserved test file is never opened here.
"""
import numpy as np

from .bias_evaluation import verbosity, loss_vector
from .calibration import calibrate, CLASS_ORDER
from .fit_calibration import metrics
from .paired_bootstrap import paired_group_bootstrap, prompt_group_key
from .symmetric_inference import symmetric_probabilities, map_swapped, validate_probabilities

CONFIGURATIONS=("M0","M1","M2","M3","M3 symmetric","E1","E2","E3","E4")
COMPARISONS=(("E3","E1"),("E2","E1"),("E4","E3"),("E4","E1"),("E4","M3"),
             ("E4","E2"),("E4","M3 symmetric"))


def evaluate_frozen_arrays(labels, normalized_prompts, lengths, base_pairs, temperatures):
    """Evaluate frozen predictions and temperatures, without fitting or selection.

    Each base pair contains original/swapped logits and original/swapped
    probabilities. Symmetric variants are constructed after class remapping.
    """
    labels=np.asarray(labels,dtype=int)
    lengths=np.asarray(lengths)
    groups=[prompt_group_key(p) for p in normalized_prompts]
    assert temperatures["class_order"]==list(CLASS_ORDER)
    variants={}
    for name in CONFIGURATIONS:
        base={"M3 symmetric":"M3","E2":"E1","E4":"E3"}.get(name,name)
        if name in ("M0","M1"):
            p=np.broadcast_to(temperatures["frozen_references"][name]["probabilities"],(len(labels),3))
            variants[(name,"uncalibrated")]=(p,p)
            continue
        z,w,p,q=base_pairs[base]
        p,q=validate_probabilities(p),validate_probabilities(q)
        symmetrical=name!=base
        if symmetrical:
            p,q=symmetric_probabilities(p,q),symmetric_probabilities(q,p)
            z,w=p,q
        fit=temperatures["models"][name]
        kind="probabilities" if symmetrical else "logits"
        assert fit["input_kind"]==kind
        variants[(name,"uncalibrated")]=(p,q)
        variants[(name,"calibrated")]=(calibrate(z,fit["temperature"],kind),calibrate(w,fit["temperature"],kind))
    results={name+" "+variant:{**metrics(labels,p,q), "verbosity":verbosity(labels,p,q,lengths)}
             for (name,variant),(p,q) in variants.items()}
    comparisons={}
    for variant in ("uncalibrated","calibrated"):
        for a,b in COMPARISONS:
            p,q=variants[(a,variant)]
            r,s=variants[(b,variant)]
            comparisons[f"{a} minus {b} ({variant})"]={
                "log_loss":paired_group_bootstrap(loss_vector(labels,p)-loss_vector(labels,r),groups),
                "tv":paired_group_bootstrap(.5*np.abs(p-map_swapped(q)).sum(1)-.5*np.abs(r-map_swapped(s)).sum(1),groups)}
    for name in temperatures["models"]:
        p,q=variants[(name,"calibrated")]
        r,s=variants[(name,"uncalibrated")]
        comparisons[f"{name} calibrated minus uncalibrated"]={
            "log_loss":paired_group_bootstrap(loss_vector(labels,p)-loss_vector(labels,r),groups),
            "tv":paired_group_bootstrap(.5*np.abs(p-map_swapped(q)).sum(1)-.5*np.abs(r-map_swapped(s)).sum(1),groups)}
    return {"metrics":results,"comparisons":comparisons}
