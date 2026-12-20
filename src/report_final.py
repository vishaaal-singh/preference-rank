"""Aggregate the frozen held-out evaluation into reports and plots."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .final_evaluation import CONFIGURATIONS, COMPARISONS

APPLICABLE=CONFIGURATIONS[2:]
VARIANTS=[f"{name} {variant}" for name in CONFIGURATIONS for variant in
          (("uncalibrated",) if name in ("M0","M1") else ("uncalibrated","calibrated"))]


def run(args):
    data=json.loads(args.metrics.read_bytes())
    m=data["metrics"]; comparisons=data["comparisons"]; cost=data["latency"]
    assert set(m)==set(VARIANTS) and len(comparisons)==21
    lines=["# Frozen held-out evaluation","",
           "The approved protocol was executed once on all 5,747 reserved test comparisons. All nine configurations and 16 variants are retained. No model, temperature, preprocessing or threshold was fitted or changed after test access.",
           "", "## Integrity and execution", "",
           f"Test rows {data['integrity']['splits']['test']['rows']:,}; normalized prompt groups {data['groups']:,}; class counts {data['integrity']['splits']['test']['class_counts']}. All frozen hashes matched, including both transformer checkpoints, classical feature artifacts, temperature artifact, configuration and evaluation sources. ID, group and swap-invariant fingerprint overlaps with training, development and calibration were all zero. All {data['execution']['tests_passed']} existing tests passed.",
           "",
           f"Test dataset SHA-256: {data['test_sha256']}.",
           f"Temperature artifact SHA-256: {data['temperature_sha256']}.",
           "",
           "## Predictive performance and calibration","",
           "| Configuration | Variant | Log loss | Accuracy | Macro F1 | Brier | ECE | MCE | Confidence | Entropy |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in VARIANTS:
        name,variant=key.rsplit(" ",1);a=m[key]
        lines.append(f"| {name} | {variant} | {a['log_loss']:.6f} | {a['accuracy']:.2%} | {a['macro_f1']:.4f} | {a['brier']:.6f} | {a['ece']:.6f} | {a['mce']:.6f} | {a['mean_confidence']:.4f} | {a['entropy']:.4f} |")
    lines += ["", "## Class-level results", "",
              "| Variant | Class | Precision | Recall | F1 | Support | Mean probability | Predicted count |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key in VARIANTS:
        a=m[key];cc=a["per_class"]
        for k,label in enumerate(("A wins","B wins","Tie")):
            lines.append(f"| {key} | {label} | {cc['precision'][k]:.4f} | {cc['recall'][k]:.4f} | {cc['f1'][k]:.4f} | {cc['support'][k]} | {a['mean_probabilities'][k]:.4f} | {a['predicted_counts'][k]} |")
    lines += ["", "Confusion matrices use actual rows and predicted columns in A/B/tie order.",""]
    for key in VARIANTS:
        lines.append(f"- {key}: {m[key]['confusion']}")
    lines += ["", "## Response-order sensitivity","",
              "Class consistency compares argmax after class remapping. Oriented hard consistency instead remaps the hard swapped class and may differ when A/B are exactly tied. TV is half the sum of absolute probability differences; positive directional position-A contrast is mean p_A minus swapped q_B. Symmetric averaging followed by positive scalar temperature scaling is equivariant by construction.",
              "", "| Variant | Swap consistency | Oriented hard consistency | Exact A/B max ties | Mean TV | Median TV | P95 TV | Max TV | Position A effect |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in VARIANTS:
        a=m[key]
        lines.append(f"| {key} | {a['swap_consistency']:.2%} | {a['oriented_hard_consistency']:.2%} | {a['exact_ab_max_ties']} | {a['mean_tv']:.6f} | {a['median_tv']:.6f} | {a['p95_tv']:.6f} | {a['max_tv']:.6f} | {a['position_a_effect']:+.6f} |")
    lines += ["", "Class-conditional direction and TV results and the 15 reliability bins for every variant are retained in final_evaluation_metrics.json.",
              "", "## Verbosity-related behavior", "",
              "Original word lengths exclude synthetic markers. The longer-response prediction rate on the human-decisive unequal-length subset counts predicted ties in the denominator. The model-own-decisive subset contains all unequal-length comparisons where the model predicts A or B.",
              "", "| Variant | Human decisive n | Human longer wins | Model longer wins same subset | Difference | Model decisive n | Own decisive longer wins | Mean longer probability |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in VARIANTS:
        v=m[key]["verbosity"]
        own="—" if v["model_longer_win_own_decisive"] is None else f"{v['model_longer_win_own_decisive']:.2%}"
        lines.append(f"| {key} | {v['human_decisive_unequal_count']} | {v['human_longer_win_rate']:.2%} | {v['model_longer_win_same_subset']:.2%} | {v['model_minus_human_rate']:+.2%} | {v['own_decisive_unequal_count']} | {own} | {v['mean_longer_probability_unequal']:.2%} |")
    lines += ["", "All five frozen signed response-length bins and their human/model class distributions, performance, consistency and TV are included in the aggregate JSON. These are descriptive associations with original length; they do not establish a causal verbosity effect.",
              "", "## Paired group bootstrap", "",
              f"2,000 resamples of the {data['groups']:,} existing normalized-prompt groups with replacement, seed 271828. Negative loss or TV difference favors the first listed intervention. Percentile intervals measure evaluation-sample uncertainty, not independent training-seed variability.",
              "", "| Prespecified comparison | Loss difference | 95% CI | TV difference | 95% CI |","|---|---:|---|---:|---|"]
    for name,v in comparisons.items():
        a,b=v["log_loss"],v["tv"]
        lines.append(f"| {name} | {a['difference']:+.6f} | [{a['ci95'][0]:+.6f}, {a['ci95'][1]:+.6f}] | {b['difference']:+.6f} | [{b['ci95'][0]:+.6f}, {b['ci95'][1]:+.6f}] |")
    lines += ["","## Computational cost", "",
              "Batch size 8, five warmups and 30 timed iterations. GPU inference synchronized before and after each batch, including padding, transfers and softmax; tokenization excluded. Classical timings include feature extraction, except constant references. Calibrated transformer cost is reported as two measured components: GPU base inference and local float64 scalar scaling. No end-to-end calibrated GPU latency is claimed.",
              "", "| Variant | Base/total median ms per batch | P95 ms | Examples/s | Local scalar median ms (GPU variants) |",
              "|---|---:|---:|---:|---:|"]
    for key in VARIANTS:
        t=cost[key]
        base=t.get("base_gpu_inference",t)
        overhead=t.get("local_cpu_temperature_overhead")
        lines.append(f"| {key} | {base['median_ms']:.3f} | {base['p95_ms']:.3f} | {base['examples_per_second']:.2f} | {overhead['median_ms']:.5f} |" if overhead else
                     f"| {key} | {base['median_ms']:.3f} | {base['p95_ms']:.3f} | {base['examples_per_second']:.2f} | — |")
    e=data["execution"]
    lines += ["",f"GPU {data['gpu_metadata']['gpu']['model']}; allocation {e['gpu_wall_seconds']}s ({e['gpu_wall_seconds']/3600:.4f} GPU-hours), eligible wait {e['eligible_wait_seconds']}s, exit code {e['exit_status']}. Python GPU invocation {data['gpu_metadata']['invocation_seconds']:.2f}s. Classical local invocation {data['classical_metadata']['invocation_seconds']:.2f}s, CPU metrics and bootstrap {data['cpu_evaluation_seconds']:.2f}s. Hardware and software details are preserved in JSON.",
              "", "## Research interpretation", ""]
    for variant in ("uncalibrated","calibrated"):
        for first,second in (("E3","E1"),("E2","E1"),("E4","E3"),("E4","E1"),("E4","M3"),("E4","E2"),("E4","M3 symmetric")):
            label=f"{first} minus {second} ({variant})"
            ci=comparisons[label]["log_loss"]["ci95"]
            diff=comparisons[label]["log_loss"]["difference"]
            tv=comparisons[label]["tv"]
            direction="lower" if ci[1]<0 else "higher" if ci[0]>0 else "uncertain direction"
            lines.append(f"- {label}: loss difference {diff:+.6f}, CI [{ci[0]:+.6f}, {ci[1]:+.6f}] ({direction}); TV difference {tv['difference']:+.6f}.")
    lines += ["", "On the held-out sample, ordinary augmentation improves log loss and reduces mean TV with paired intervals excluding zero. The directional A-position contrast increases with augmentation despite lower average discrepancy. Symmetric inference improves both transformer checkpoints and achieves probability-level TV zero. Calibrated symmetric M3 has the lowest observed log loss; the calibrated E4 versus M3 symmetric loss interval is positive. All fixed configurations are preserved without test-based selection.", "Temperature scaling lowers all seven observed log losses without altering hard-label accuracy. The E1 and E3 loss improvements have paired intervals excluding zero; the other calibration-specific loss intervals include zero. E2, E4 and ordinary M3 ECE increase, and M2 Brier increases slightly.", "The human longer-response win rate is 61.59% among 3,929 decisive unequal-length rows. E1 and E3 ordinary predicted rates are 48.99% and 48.92%, calibrated E4 is 50.75%, and calibrated symmetric M3 is 65.87%, including predicted ties in the denominator. These differences are observational.", "Symmetric configurations maintain probability-level agreement by construction; consistency alone does not establish correctness or fairness. The main E1/E3 experiment matched training budget, initialization, sampler, hardware and software at one seed. Earlier budget selection used different A100/V100 environments. Calibration is fitted on the independent reserve and evaluated here without adjustment. No additional tuning, model selection or deployment took place.",""]
    lines += ["## Reproduction", "", "~~~text", ".venv/Scripts/python.exe -B -m src.verify_final --output models/final-evaluation/integrity.json", ".venv-transformer/Scripts/python.exe -B -m unittest discover -s tests", "python -B -m src.heldout_gpu --config config/calibration_v1.json --temperatures config/temperatures_v1.json --checkpoint checkpoint --standard two_epoch_run_v100 --augmented augmented_run --test test.jsonl.gz --cache cache --output final_evaluation_run", ".venv/Scripts/python.exe -B -m src.run_final_evaluation classical --test data/splits/test.jsonl.gz --temperatures config/temperatures_v1.json --classical models/baseline --artifacts models/final-evaluation --report reports/final_evaluation_metrics.json", ".venv/Scripts/python.exe -B -m src.run_final_evaluation evaluate --test data/splits/test.jsonl.gz --temperatures config/temperatures_v1.json --classical models/baseline --artifacts models/final-evaluation --report reports/final_evaluation_metrics.json", ".venv/Scripts/python.exe -B -m src.report_final --metrics reports/final_evaluation_metrics.json --report reports", "~~~"]
    args.report.mkdir(parents=True,exist_ok=True)
    (args.report/"final_evaluation_summary.md").write_text("\n".join(lines),encoding="utf-8")
    figures=args.report/"figures/final_evaluation";figures.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        fig.tight_layout();fig.savefig(figures/(name+".png"),dpi=180);plt.close(fig)
    x=np.arange(len(CONFIGURATIONS))
    for key,ylabel in (("log_loss","Held-out log loss"),("accuracy","Accuracy"),("macro_f1","Macro F1"),
                       ("brier","Multiclass Brier"),("ece","Top-label ECE"),("mean_tv","Mean total variation"),
                       ("swap_consistency","Mapped swap consistency")):
        fig,ax=plt.subplots(figsize=(10,4))
        ax.bar(x-.18,[m[n+" uncalibrated"][key] for n in CONFIGURATIONS],.36,label="Uncalibrated")
        ax.bar(x[2:]+.18,[m[n+" calibrated"][key] for n in APPLICABLE],.36,label="Calibrated")
        ax.set_xticks(x,CONFIGURATIONS,rotation=20);ax.set_ylabel(ylabel);ax.set_ylim(bottom=0);ax.legend();save(fig,key)
    fig,axes=plt.subplots(3,3,figsize=(10,9),sharex=True,sharey=True)
    for name,ax in zip(CONFIGURATIONS,axes.flat):
        ax.plot([0,1],[0,1],linestyle="--",color="gray")
        for variant,color in (("uncalibrated","#3266a8"),("calibrated","#b34d39")):
            if name+" "+variant not in m: continue
            bins=[b for b in m[name+" "+variant]["bins"] if b["count"]]
            ax.scatter([b["mean_confidence"] for b in bins],[b["empirical_accuracy"] for b in bins],
                       s=[max(8,b["count"]/30) for b in bins],label=variant,alpha=.7,color=color)
        ax.set_title(f"{name} (n=5,747)");ax.set(xlabel="Confidence",ylabel="Accuracy",xlim=(0,1),ylim=(0,1))
    axes[0,2].legend(fontsize=8);save(fig,"reliability")
    fig,axes=plt.subplots(4,4,figsize=(12,12))
    vmax=max(np.max(m[k]["confusion"]) for k in VARIANTS)
    for key,ax in zip(VARIANTS,axes.flat):
        matrix=np.array(m[key]["confusion"]);ax.imshow(matrix,cmap="Blues",vmin=0,vmax=vmax)
        for i in range(3):
            for j in range(3): ax.text(j,i,str(matrix[i,j]),ha="center",va="center",fontsize=8)
        ax.set_title(key,fontsize=8);ax.set_xticks(range(3),["A","B","Tie"]);ax.set_yticks(range(3),["A","B","Tie"])
        ax.set(xlabel="Predicted",ylabel="Actual")
    save(fig,"confusion_matrices")
    fig,ax=plt.subplots(figsize=(9,9))
    for i,(name,stats) in enumerate(comparisons.items()):
        a=stats["log_loss"];v=a["difference"];lo,hi=a["ci95"]
        # Percentile intervals need not contain the observed point estimate.
        ax.hlines(i,lo,hi,color="#3266a8");ax.plot(v,i,"o",color="#b34d39",markersize=4)
    ax.axvline(0,color="gray",linestyle="--");ax.set_yticks(range(len(comparisons)),list(comparisons),fontsize=8)
    ax.set_xlabel("Paired log-loss difference (95% interval)");save(fig,"bootstrap_intervals")
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    selected=["E1 uncalibrated","E3 uncalibrated","E4 calibrated","M3 symmetric calibrated"]
    for k,ax in enumerate(axes):
        bins=m[selected[0]]["verbosity"]["bins"]
        ax.plot(range(5),[b["human_rates"][k] for b in bins],marker="o",color="black",label="Human")
        for name in selected:
            ax.plot(range(5),[b["mean_probabilities"][k] for b in m[name]["verbosity"]["bins"]],marker=".",label=name)
        ax.set_title(("A wins","B wins","Tie")[k]);ax.set_xticks(range(5),[b["bin"] for b in bins],rotation=30)
    axes[0].set_ylabel("Preference probability");axes[-1].legend(fontsize=7);save(fig,"verbosity")
    fig,ax=plt.subplots(figsize=(10,4))
    ax.bar(x-.18,[cost[n+" uncalibrated"]["median_ms"] for n in CONFIGURATIONS],.36,label="Uncalibrated base")
    for i,n in enumerate(APPLICABLE,2):
        t=cost[n+" calibrated"]
        if "base_gpu_inference" not in t: ax.bar(i+.18,t["median_ms"],.36,color="#b34d39",label="Calibrated total" if i==2 else None)
    ax.set_xticks(x,CONFIGURATIONS,rotation=20);ax.set_ylabel("Median ms / 8 comparisons");ax.legend();save(fig,"latency")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--metrics",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    run(parser.parse_args())

