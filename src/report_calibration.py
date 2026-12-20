"""Publication figures and frozen held-out protocol for the completed calibration."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .calibration_data import file_sha256

ORDER=["M0","M1","M2","M3","M3 symmetric","E1","E2","E3","E4"]
FIT=ORDER[2:]


def run(args):
    result=json.loads(args.metrics.read_bytes())
    execution=json.loads(args.execution.read_bytes())
    result["execution"]=execution
    args.metrics.write_text(json.dumps(result,indent=2)+"\n")
    models=result["models"]
    lines=["# Probability calibration","",
           "Temperature scaling was fitted only to the 1,724 reserved calibration rows. These are in-sample calibration diagnostics; independent generalization remains unmeasured. All model weights, feature definitions and inference arrangements were preserved.",
           "", "## Dataset isolation", "",
           f"Calibration rows: 1,724, groups: {result['calibration_data']['group_counts']['calibration_validation.jsonl.gz']}. Training and development IDs and normalized prompt groups have zero overlap with calibration. All three accessed split checksums match the saved manifests. Prior experiment reports record training/development-only model fitting and selection; calibration entered no previous model fitting. The held-out test file was not opened.",
           "", "## Method", "",
           "Positive scalar T optimized in float64 by bounded scalar minimization over log(T) in [-8, 8]. Identity T=1 is explicitly included. Ordinary outputs use logits; symmetric outputs use log probabilities of the already-averaged pair. Zero probabilities are floored at 1e-15 before taking logs; shifted log-sum-exp stabilizes normalization. M0 and M1 retain their original constant probabilities.",
           "", "| Configuration | T | Before loss | After loss | Before ECE | After ECE | Before Brier | After Brier | Accuracy before/after | Macro F1 before/after |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for name in ORDER:
        m=models[name];a,b=m["before"],m["after"];t=m["fit"]["temperature"] if m["fit"] else 1.
        lines.append(f"| {name} | {t:.5f} | {a['log_loss']:.6f} | {b['log_loss']:.6f} | {a['ece']:.5f} | {b['ece']:.5f} | {a['brier']:.5f} | {b['brier']:.5f} | {a['accuracy']:.2%} / {b['accuracy']:.2%} | {a['macro_f1']:.4f} / {b['macro_f1']:.4f} |")
    lines += ["", "| Configuration | Identity NLL | Fitted NLL | Converged | Iterations | Argmax changes |","|---|---:|---:|---|---:|---:|"]
    for name in FIT:
        m=models[name];f=m["fit"]
        lines.append(f"| {name} | {f['identity_nll']:.8f} | {f['fitted_nll']:.8f} | {f['converged']} | {f['iterations']} | {m['argmax_changes']} |")
    lines += ["", "## Confidence, calibration and order metrics", "",
              "| Configuration | MCE before/after | Mean confidence before/after | Entropy before/after | Swap consistency before/after | Mean TV before/after |","|---|---|---|---|---|---|"]
    for name in ORDER:
        a,b=models[name]["before"],models[name]["after"]
        lines.append(f"| {name} | {a['mce']:.5f} / {b['mce']:.5f} | {a['mean_confidence']:.4f} / {b['mean_confidence']:.4f} | {a['entropy']:.4f} / {b['entropy']:.4f} | {a['swap_consistency']:.2%} / {b['swap_consistency']:.2%} | {a['mean_tv']:.6f} / {b['mean_tv']:.6f} |")
    ece_improved=[n for n in FIT if models[n]["after"]["ece"]<models[n]["before"]["ece"]]
    ece_worse=[n for n in FIT if models[n]["after"]["ece"]>models[n]["before"]["ece"]]
    brier_improved=[n for n in FIT if models[n]["after"]["brier"]<models[n]["before"]["brier"]]
    lines += ["", "Before scaling, ordinary E1 and E3 exhibit mean confidence above observed accuracy; temperatures around 1.4 soften these distributions and bring their mean confidence closer to accuracy. E2 has higher ECE after scaling even though its NLL decreases. M2 Brier score increases slightly. The reliability diagrams use marker sizes reflecting bin counts; sparsely populated high-confidence bins can have volatile empirical accuracy.",f"Reliability diagrams use 15 equal-width confidence bins, with counts and per-bin accuracy/confidence in calibration_metrics.json. ECE decreased for {', '.join(ece_improved) or 'none'}; ECE increased for {', '.join(ece_worse) or 'none'}. Brier improved for {', '.join(brier_improved) or 'none'}. NLL optimization targets log loss; ECE and Brier behavior is measured separately.",
              "Top-label ECE weights each nonempty bin's absolute confidence-accuracy gap by its fraction of rows. MCE is the largest absolute gap among nonempty bins. Entropy and Brier use the original evaluation definitions.",
              "", "## Equivariance verification", "",
              "For a permutation S of class coordinates, log, scalar division, exponentiation and the normalization sum commute with S. Therefore scale(S(p),T) = S(scale(p,T)). Temperature is applied after symmetric averaging with the same T in both orientations. Positive temperature preserves logit ranking; float32 input rounding can produce exact ties, and lowest-index argmax can break oriented hard-class consistency.",
              "", "| Symmetric configuration | Max TV before | Max TV after | Oriented hard consistency before/after | Exact A/B max ties before/after |","|---|---:|---:|---|---|"]
    for name in ("M3 symmetric","E2","E4"):
        a,b=models[name]["before"],models[name]["after"]
        lines.append(f"| {name} | {a['max_tv']:.3g} | {b['max_tv']:.3g} | {a['oriented_hard_consistency']:.2%} / {b['oriented_hard_consistency']:.2%} | {a['exact_ab_max_ties']} / {b['exact_ab_max_ties']} |")
    lines += ["", "## Cost and reproduction", "",
              f"GPU: {result['gpu_inference']['gpu']['model']}, PBS wall {execution['gpu_wall_seconds']}s ({execution['gpu_wall_seconds']/3600:.4f} GPU-hours), eligible wait {execution['eligible_wait_seconds']}s, exit {execution['exit_status']}. Python GPU inference invocation {result['gpu_inference']['invocation_seconds']:.2f}s. Local scalar-fit/evaluation invocation {result['cpu_seconds']:.2f}s (classical feature inference was cached earlier; its isolated runtime was not recorded). All {execution['tests_passed']} unit/integration tests passed.",
              "Paired prediction caches are private and tied to model and split checksums. Temperature artifacts include exact checkpoint hashes, feature artifact hashes, inference definitions, class ordering, input kind, fitted temperature, calibration checksum and source hashes.",
              "", "~~~text",
              "python -B -m src.calibration_gpu --config config/calibration_v1.json --checkpoint checkpoint --standard two_epoch_run_v100 --augmented augmented_run --calibration calibration_validation.jsonl.gz --cache cache --output calibration_run",
              ".venv/Scripts/python.exe -B -m src.fit_calibration --calibration data/splits/calibration_validation.jsonl.gz --config config/calibration_v1.json --artifacts models/calibration --classical models/baseline --baseline reports/baseline_metrics.json --temperatures config/temperatures_v1.json --report reports/calibration_metrics.json",
              ".venv/Scripts/python.exe -B -m src.report_calibration --metrics reports/calibration_metrics.json --execution models/calibration/execution.json --temperatures config/temperatures_v1.json --manifest data/splits/manifest.json --report reports",
              ".venv-transformer/Scripts/python.exe -B -m unittest discover -s tests",
              "~~~", "", "No model was retrained, no configuration was selected or discarded, and no held-out evaluation was executed."]
    (args.report/"calibration_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    figures=args.report/"figures/calibration";figures.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        fig.tight_layout();fig.savefig(figures/(name+".png"),dpi=180);plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(10,9),sharex=True,sharey=True)
    for name,ax in zip(ORDER,axes.flat):
        ax.plot([0,1],[0,1],linestyle="--",color="gray")
        for key,color in (("before","#3266a8"),("after","#b34d39")):
            filled=[b for b in models[name][key]["bins"] if b["count"]]
            ax.scatter([b["mean_confidence"] for b in filled],[b["empirical_accuracy"] for b in filled],
                       s=[max(8,b["count"]/12) for b in filled],alpha=.7,label=key,color=color)
        ax.set_title(f"{name} (n=1,724)");ax.set(xlim=(0,1),ylim=(0,1),xlabel="Confidence",ylabel="Accuracy")
    axes[0,0].legend();fig.suptitle("Reliability by confidence bin (marker area reflects bin count)",fontsize=12);save(fig,"reliability_diagrams")
    fig,axes=plt.subplots(3,3,figsize=(11,8),sharex=True)
    for name,ax in zip(FIT,axes.flat):
        m=models[name]["confidence_histogram"];edges=np.array(m["edges"]);x=(edges[:-1]+edges[1:])/2
        for key,color in (("before","#3266a8"),("after","#b34d39")):
            ax.step(x,m[key],where="mid",label=key,color=color)
        ax.set_title(f"{name} (n=1,724)");ax.set(xlim=(0,1),xlabel="Confidence",ylabel="Count")
    for ax in axes.flat[len(FIT):]: ax.set_visible(False)
    axes[0,0].legend();save(fig,"confidence_histograms")
    x=np.arange(len(ORDER))
    for key,ylabel in (("log_loss","Multiclass log loss"),("ece","Top-label ECE"),("brier","Multiclass Brier score")):
        fig,ax=plt.subplots(figsize=(10,4))
        for offset,variant in ((-.18,"before"),(.18,"after")):
            ax.bar(x+offset,[models[n][variant][key] for n in ORDER],.36,label=variant)
        ax.set_xticks(x,ORDER,rotation=20);ax.set_ylabel(ylabel);ax.set_ylim(bottom=0);ax.legend();save(fig,key)
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(FIT,[models[n]["fit"]["temperature"] for n in FIT])
    ax.axhline(1,color="gray",linestyle="--",label="Identity");ax.set_ylabel("Temperature");ax.set_ylim(bottom=0);ax.legend();save(fig,"temperatures")
    fig,axes=plt.subplots(3,3,figsize=(10,8))
    for name,ax in zip(FIT,axes.flat):
        curve=models[name]["objective_curve"];f=models[name]["fit"]
        ax.plot(curve["temperatures"],curve["nll"]);ax.axvline(1,color="gray",linestyle="--")
        ax.scatter(f["temperature"],f["fitted_nll"],color="#b34d39")
        ax.set(xscale="log",xlabel="Temperature",ylabel="Mean calibration NLL",title=name)
        ax.set_xticks([.2,.5,1,2,5],["0.2","0.5","1","2","5"])
        ax.minorticks_off()
    for ax in axes.flat[len(FIT):]: ax.set_visible(False)
    save(fig,"objective_curves")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,key,label in zip(axes,("swap_consistency","mean_tv"),("Swap consistency","Mean total variation")):
        for offset,variant in ((-.18,"before"),(.18,"after")):
            ax.bar(x+offset,[models[n][variant][key] for n in ORDER],.36,label=variant)
        ax.set_xticks(x,ORDER,rotation=30);ax.set_ylabel(label);ax.set_ylim(bottom=0)
        if key=="swap_consistency": ax.set_ylim(0,1.05)
    axes[0].legend();save(fig,"order_consistency")
    manifest=json.loads(args.manifest.read_bytes())
    artifact=json.loads(args.temperatures.read_bytes())
    protocol=["# Frozen held-out evaluation protocol","",
              "Protocol prepared before held-out access. The test file remains unopened. The reserved manifest declares 5,747 comparisons. The manifest-recorded expected SHA-256 is "+manifest["output_sha256"]["test.jsonl.gz"]+". Verify the actual file checksum only after explicit approval to access it.",
              "", "## Frozen configurations", "",
              "| Configuration | Model/inference | Temperature variants |","|---|---|---|"]
    definitions={"M0":"Uniform","M1":"Training class prior","M2":"TF-IDF logistic regression","M3":"Enhanced logistic regression",
                 "M3 symmetric":"Enhanced logistic regression, probability averaging","E1":"Standard two-epoch DeBERTa ordinary",
                 "E2":"Standard two-epoch DeBERTa symmetric","E3":"Swap-augmented two-epoch DeBERTa ordinary",
                 "E4":"Swap-augmented two-epoch DeBERTa symmetric"}
    for name in ORDER:
        protocol.append(f"| {name} | {definitions[name]} | {'Unchanged reference' if name in ('M0','M1') else 'Uncalibrated and frozen fitted T'} |")
    protocol += ["", "## Evaluation plan", "",
                 "- Primary metric: mean multiclass log loss, fixed A wins/B wins/tie ordering. Report accuracy, macro F1, class precision/recall/F1, confusion matrix and class probabilities.",
                 "- Calibration: multiclass Brier score, 15 equal-width top-label ECE, MCE, confidence, entropy and reliability bin counts. Report both variants. Do not fit new temperatures.",
                 "- Paired order analysis: same original and swapped input IDs and remapped labels, argmax consistency, TV mean/median/P95/max, directional first-slot effect and per-true-class statistics. Distinguish probability equivariance and hard-argmax ties.",
                 "- Verbosity: original word lengths excluding inserted missing/blank turns, signed log length ratio, five frozen bins and human-decisive/unequal denominators previously defined. Report model-own-decisive denominator and longer-response probabilities.",
                 "- Paired group bootstrap: 2,000 replicates, seed 271828, canonical JSON of existing normalized prompt groups; resample complete groups with replacement, keep pairing, compute per-example mean NLL and TV differences. Percentile 95% intervals. Negative difference indicates improvement.",
                 "- Separate comparisons for both calibrated and uncalibrated variants: E3–E1, E2–E1, E4–E3, E4–E1, E4–M3, E4–E2 and E4–M3 symmetric. Also compare calibrated versus uncalibrated for each applicable model. Preserve every configuration regardless of observed performance.",
                 "- Cost: record GPU and CPU software/hardware, batch size eight, five warmups, 30 timed iterations, synchronized GPU, median/P95 latency, throughput, tokenization/feature processing inclusion and scheduler time. Use cached paired predictions and frozen model weights.",
                 "- Verify test IDs, groups and manifest assignment isolation from all other splits only after approval. Save row-level predictions privately, aggregate metrics and figures in reports. No further tuning, reranking or selection after test evaluation.",
                 "", "## Frozen hashes", "",
                 f"Temperature artifact SHA-256: {file_sha256(args.temperatures)}.",
                 f"Calibration configuration SHA-256: {artifact['configuration_sha256']}.",
                 f"Calibration dataset SHA-256: {artifact['calibration_sha256']}.",
                 "", "| Configuration | Checkpoint SHA-256 | Fitted T |","|---|---|---:|"]
    for name in FIT:
        m=artifact["models"][name]
        protocol.append(f"| {name} | {m['checkpoint_sha256']} | {m['temperature']:.12g} |")
    protocol += ["", "Frozen classical feature hashes:", ""]+[f"- {name}: {sha}" for name,sha in artifact["classical_artifacts"].items()]
    protocol += ["", "Frozen inference and calibration source hashes:", ""]+[f"- {name}: {sha}" for name,sha in artifact["source_sha256"].items()]
    protocol += ["", f"M0/M1 reference baseline report SHA-256: {artifact['baseline_reference_sha256']}.",
                 "The pure array evaluation engine src/final_evaluation.py was tested only with synthetic fixtures. It applies frozen temperature parameters and fixed comparisons. Actual test prediction generation and evaluation require explicit approval. No held-out metrics are available."]
    (args.report/"final_evaluation_protocol.md").write_text("\n".join(protocol)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("metrics","execution","temperatures","manifest","report"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(parser.parse_args())

