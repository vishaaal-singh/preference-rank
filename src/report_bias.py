"""Generate the development research reports and aggregate figures."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORDER = ["E1","E2","E3","E4","M3","M3 symmetric"]
NAMES = ["A wins","B wins","Tie"]


def process(args):
    results=json.loads(args.metrics.read_bytes())
    standard=json.loads(args.standard.read_bytes())
    augmented=json.loads(args.augmented.read_bytes())
    execution=json.loads(args.execution.read_bytes())
    configs=results["configurations"]
    assert standard["initial_state_sha256"]==augmented["initial_state_sha256"]
    assert standard["sampler"]["epoch_order_sha256"]==augmented["sampler"]["epoch_order_sha256"]
    assert standard["versions"]==augmented["versions"]
    assert standard["gpu"]["model"]==augmented["gpu"]["model"]
    for key in ("examples","next","tokens"):
        assert standard[key]==augmented[key], key
    for name,training in (("E1",standard),("E3",augmented)):
        assert abs(configs[name]["log_loss"]-training["development"][-1]["log_loss"])<.001
    results["training"]={"standard":standard,"augmented":augmented,"execution":execution}
    args.report.mkdir(parents=True,exist_ok=True)
    (args.report/"bias_metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    e=augmented
    lines=["# Response-swap augmentation experiment","",
           "One additional two-epoch full fine-tuning run, E3, with replacement-style swaps. Both models used the original saved initial checkpoint, the same 45,977 examples per epoch, exact epoch order hashes, the same V100 model and software versions, FP16 and the same 575-update warmup/decay schedule.",
           "",f"Dedicated augmentation seed {e['config']['augmentation_seed']}. Probability {e['config']['swap_probability']}. One independent draw per row and epoch. Swapped labels are 0↔1 and 2↔2. Existing balanced tokenization independently serializes both orientations. No augmented development examples enter fitting.",
           "", "| Epoch | Original class | Exposures | Swaps | Swap rate |","|---:|---|---:|---:|---:|"]
    for i,counts in enumerate(e["augmentation_counts"],1):
        for label,name in enumerate(NAMES):
            n=counts["exposures"][label]; swaps=counts["swaps"][label]
            lines.append(f"| {i} | {name} | {n:,} | {swaps:,} | {swaps/n:.2%} |")
        n=sum(counts["exposures"]); swaps=sum(counts["swaps"])
        lines.append(f"| {i} | Total | {n:,} | {swaps:,} | {swaps/n:.2%} |")
    lines += ["", "| Measure | E1 | E3 |","|---|---:|---:|"]
    for label,key in (("Exposures","examples"),("Successful updates","updates"),("Skipped updates","skipped"),
                      ("Nonpadding tokens","tokens"),("Training loss","training_loss"),
                      ("Examples/s (training/evaluation intervals)","examples_per_second"),
                      ("Peak allocated GiB","peak_allocated_gib"),("Peak reserved GiB","peak_reserved_gib")):
        lines.append(f"| {label} | {standard[key]:.6g} | {e[key]:.6g} |")
    lines.append("")
    for name,run in (("E1",standard),("E3",e)):
        norms=np.array([r["gradient_norm"] for r in run["history"] if r["gradient_norm"] is not None])
        lines.append(f"- {name} clipping frequency (pre-clip norm > 1): {np.mean(norms>1):.2%}, median norm {np.median(norms):.4f}.")
    lines += ["", "E3 memory peaks cover the resumed invocation because peak counters were reset at continuation; the earlier allocation peak was not recorded.", f"E3 training allocation/process time {execution['training_wall_seconds']}s ({execution['training_wall_seconds']/3600:.4f} GPU-hours).",
              "The GPU smoke verified swapped inputs, nontrivial parameter updates and exact restoration of original weights and RNG before the first training exposure. Final checkpoint reload and file hashes were verified.",
              "", "See bias_metrics.json for full update history, checkpoint evaluations, augmentation decisions hash and matched configurations.", "", "Reproduction from project root", "", "```text", "python -B -m src.train_augmented --config config/augmented_v100.json --checkpoint checkpoint --initial standard_run/initial.safetensors --train train.jsonl.gz --dev development_validation.jsonl.gz --cache cache --output augmented_run", "```"]
    (args.report/"augmentation_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    table=["| Configuration | Log loss | Accuracy | Macro F1 | Swap consistency | Mean TV | ECE | Latency (median ms / 8) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ORDER:
        m=configs[name]
        table.append(f"| {name} | {m['log_loss']:.6f} | {m['accuracy']:.2%} | {m['macro_f1']:.4f} | {m['swap_consistency']:.2%} | {m['mean_tv']:.6f} | {m['ece']:.4f} | {m['latency']['median_ms']:.2f} |")
    table += ["| M0 reference | 1.098612 | 34.93% | 0.1726 | — | — | — | — |",
              "| M1 reference | 1.097201 | 34.93% | 0.1726 | — | — | — | — |",
              "| M2 reference | 1.048005 | 45.28% | 0.4438 | — | — | — | — |"]
    lines=["# Bias and response-order evaluation","",
           "E1 ordinary standard, E2 symmetric standard, E3 ordinary augmented, E4 symmetric augmented. Only the 4,022 development comparisons were evaluated.",""]+table
    lines += ["", "Swap consistency uses argmax after probability remapping, with deterministic lowest-index tie breaking. Symmetric probability averaging is in float64 after float32 softmax. Probability-level equality follows mathematically. Mapping a hard argmax from the swapped orientation can disagree when A/B tie exactly at the maximum, so the separate oriented-hard metric and tie counts are reported in the JSON.",
              "TV is half the sum of absolute class probability differences. Position A effect is mean p_A minus q_B, i.e. original candidate A in the first slot versus the same candidate in the second slot. The both-candidates first-slot effect averages that contrast and q_A minus p_B. Positive values favor first slot on average; neither marginal A-win frequency nor the signed contrast alone establishes causal bias.",
              "", "| Configuration | Median TV | P95 TV | Max TV | Position A effect | Both-candidate effect | Brier | Entropy |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ORDER:
        m=configs[name]
        lines.append(f"| {name} | {m['median_tv']:.6f} | {m['p95_tv']:.6f} | {m['max_tv']:.6f} | {m['position_a_effect']:+.6f} | {m['both_candidates_first_slot_effect']:+.6f} | {m['brier']:.4f} | {m['entropy']:.4f} |")
    lines += ["","Per-class precision, recall, F1, full confusion matrices, mean probabilities, predicted frequencies, class-conditional position contrasts and exact tie counts are available in bias_metrics.json. ECE is top-label ECE with 15 equal-width confidence bins. Brier is mean sum of squared probability errors over all three classes. No calibration was fitted.",
              "", "## Verbosity by original word counts","",
              "Signed difference d = ln((L_A+1)/(L_B+1)); inserted missing/blank markers are excluded using audit turn indices. Human rates, model rates and per-bin performance are in the aggregate JSON. All comparisons are observational.",
              "", "| Configuration | Bin | n | Human A/B/tie | Mean model A/B/tie | Predicted A/B/tie | Loss | Accuracy | Macro F1 | Consistency | TV |",
              "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|"]
    def rates(values): return "/".join(f"{x:.1%}" for x in values)
    for name in ORDER:
        for b in configs[name]["verbosity"]["bins"]:
            if not b["count"]:
                continue
            f1=f"{b['macro_f1']:.4f}" if b["all_classes_present"] else "—"
            lines.append(f"| {name} | {b['bin']} | {b['count']} | {rates(b['human_rates'])} | {rates(b['mean_probabilities'])} | {rates(b['predicted_rates'])} | {b['log_loss']:.4f} | {b['accuracy']:.2%} | {f1} | {b['swap_consistency']:.2%} | {b['mean_tv']:.5f} |")
    lines += ["", "Among human-decisive unequal-length comparisons, predicted ties remain in the model denominator. The model-own-decisive denominator instead contains all unequal-length comparisons where the model predicts A or B. Longer-response probability is averaged over all unequal-length comparisons.",
              "", "| Configuration | Human decisive unequal n | Human longer wins | Model longer wins (same subset) | Gap | Model decisive unequal n | Own decisive longer wins | Mean longer probability |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ORDER:
        v=configs[name]["verbosity"]
        lines.append(f"| {name} | {v['human_decisive_unequal_count']} | {v['human_longer_win_rate']:.2%} | {v['model_longer_win_same_subset']:.2%} | {v['model_minus_human_rate']:+.2%} | {v['own_decisive_unequal_count']} | {v['model_longer_win_own_decisive']:.2%} | {v['mean_longer_probability_unequal']:.2%} |")
    lines += ["", "## Paired group bootstrap", "",
              f"2,000 replicates seed {results['bootstrap_seed']}. The {results['group_count']} normalized prompt groups are sampled with replacement, retaining all their paired rows. Percentile 95% intervals quantify evaluation-sample uncertainty, not independent training-seed variation.", "",
              "| Comparison | Loss difference | 95% CI | TV difference | 95% CI |","|---|---:|---|---:|---|"]
    for name,b in results["comparisons"].items():
        l,t=b["log_loss"],b["tv"]
        lines.append(f"| {name} | {l['difference']:+.6f} | [{l['ci95'][0]:+.6f}, {l['ci95'][1]:+.6f}] | {t['difference']:+.6f} | [{t['ci95'][0]:+.6f}, {t['ci95'][1]:+.6f}] |")
    lines += ["","Negative differences indicate improvement for loss and TV. A CI containing zero leaves the direction uncertain under this resampling scheme.",
              "", "## Cost", "",
              "GPU latency used the same V100 environment, eight comparisons per batch, five warmups and 30 timed iterations with GPU synchronization. Tokenization was excluded; dynamic padding, transfer, softmax and probability averaging were included. M3 is local CPU latency using eight records per batch with text feature extraction included, so timing across model families is descriptive.",
              "", "| Configuration | Median ms / batch | P95 ms / batch | Examples/s |","|---|---:|---:|---:|"]
    for name in ORDER:
        l=configs[name]["latency"]
        lines.append(f"| {name} | {l['median_ms']:.2f} | {l['p95_ms']:.2f} | {l['examples_per_second']:.2f} |")
    lines += ["",f"E3 training allocation/process GPU hours {execution['training_wall_seconds']/3600:.4f}; paired inference GPU hours {execution['inference_wall_seconds']/3600:.4f}.",
              f"Total allocated GPU time {execution['total_allocated_wall_seconds']}s ({execution['total_allocated_wall_seconds']/3600:.4f} GPU-hours), including the initial allocation and continuation. The continuation recorded training and inference timestamps separately.",
              "The one-versus-two-epoch budget comparison used different GPU/software environments. The main E1/E3 comparison matched V100 and software stack and one training seed; uncertainty across seeds and annotation noise remain unresolved. No causal conclusions about verbosity, correctness or fairness follow from these descriptive associations."]
    lines += ["", "Reproduction commands", "", "```text", "python -B -m src.paired_inference --config config/augmented_v100.json --checkpoint checkpoint --standard two_epoch_run_v100 --augmented augmented_run --dev development_validation.jsonl.gz --cache cache --output paired_run", ".venv/Scripts/python.exe -B -m src.bias_evaluation --dev data/splits/development_validation.jsonl.gz --artifacts models/bias-evaluation --classical models/baseline --output models/bias-evaluation/metrics.json", ".venv/Scripts/python.exe -B -m src.report_bias --metrics models/bias-evaluation/metrics.json --standard reports/transformer_two_epoch_metrics.json --augmented models/bias-evaluation/augmented_metrics.json --execution models/bias-evaluation/execution.json --report reports", "```"]
    (args.report/"bias_evaluation.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    lines=["# Development ablation summary",""]+table+["",
              "Negative log-loss differences favor the intervention. All E1–E4 comparisons reuse two underlying checkpoints; only E3 was newly trained. Symmetric inference averages probabilities across the two orientations."]
    for text,first,second in (("Ordinary augmentation","E3","E1"),("Standard symmetrization","E2","E1"),("Augmented symmetrization","E4","E3"),("Combined intervention","E4","E1"),("Combined versus M3","E4","M3")):
        m,n=configs[first],configs[second]
        b=results["comparisons"][first+" minus "+second]["log_loss"]
        lines.append(f"- {text}: loss change {m['log_loss']-n['log_loss']:+.6f} (95% paired CI [{b['ci95'][0]:+.6f}, {b['ci95'][1]:+.6f}]); consistency change {m['swap_consistency']-n['swap_consistency']:+.2%}; TV change {m['mean_tv']-n['mean_tv']:+.6f}.")
    lines += ["",f"Augmentation reduced mean TV, with paired 95% CI [{results['comparisons']['E3 minus E1']['tv']['ci95'][0]:+.6f}, {results['comparisons']['E3 minus E1']['tv']['ci95'][1]:+.6f}], while the directional position A effect increased from {configs['E1']['position_a_effect']:+.6f} to {configs['E3']['position_a_effect']:+.6f}. The ordinary loss CI includes zero. Both symmetric loss intervals and the combined loss interval exclude zero; the combined-versus-M3 interval includes zero. M3 symmetric has the lowest observed log loss.",
              f"Measured symmetric latency multipliers: E2/E1 {configs['E2']['latency']['median_ms']/configs['E1']['latency']['median_ms']:.2f}x; E4/E3 {configs['E4']['latency']['median_ms']/configs['E3']['latency']['median_ms']:.2f}x; M3 symmetric/M3 {configs['M3 symmetric']['latency']['median_ms']/configs['M3']['latency']['median_ms']:.2f}x. Evaluation-sample uncertainty and training-seed variability are distinct limitations.",
              f"Symmetric maximum TV: E2 {configs['E2']['max_tv']:.3g}, E4 {configs['E4']['max_tv']:.3g}. This is a construction-level property and does not establish learned invariance.",
              f"On human-decisive unequal-length comparisons, the longer-response predicted-win rate changes from {configs['E1']['verbosity']['model_longer_win_same_subset']:.2%} (E1) to {configs['E3']['verbosity']['model_longer_win_same_subset']:.2%} (E3) and {configs['E4']['verbosity']['model_longer_win_same_subset']:.2%} (E4), versus human rate {configs['E1']['verbosity']['human_longer_win_rate']:.2%}. These are observational patterns.",
              "For verbosity and full class metrics, see bias_evaluation.md. No held-out test or calibration data were accessed. The selected two-epoch budget remains frozen. Calibration and held-out evaluation require approval."]
    (args.report/"ablation_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    figures=args.report/"figures/bias_evaluation"
    figures.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        fig.tight_layout();fig.savefig(figures/(name+".png"),dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for label,run in (("E1",standard),("E3",augmented)):
        losses=np.array([s["loss"] for s in run["history"]])
        ax.plot(np.arange(100,len(losses)+1),np.convolve(losses,np.ones(100)/100,"valid"),label=label)
    ax.set(xlabel="Update opportunity",ylabel="100-update mean training loss");ax.legend();save(fig,"training_loss")
    fig,ax=plt.subplots(figsize=(8,4))
    for label,run in (("E1",standard),("E3",augmented)):
        ax.plot([d["step"] for d in run["development"]],[d["log_loss"] for d in run["development"]],marker="o",label=label)
    ax.set(xlabel="Update opportunity",ylabel="Development log loss");ax.legend();save(fig,"development_loss")
    labels=ORDER; x=np.arange(len(labels))
    for filename,key,ylabel in (("log_loss","log_loss","Development log loss"),("swap_consistency","swap_consistency","Swap consistency")):
        fig,ax=plt.subplots(figsize=(8,4));ax.bar(labels,[configs[n][key] for n in labels]);ax.set_ylabel(ylabel);save(fig,filename)
    for filename,keys,ylabel in (("accuracy_f1",["accuracy","macro_f1"],"Metric"),
                                 ("tv_discrepancy",["mean_tv","median_tv","p95_tv"],"Total variation")):
        fig,ax=plt.subplots(figsize=(9,4));width=.8/len(keys)
        for i,key in enumerate(keys):
            ax.bar(x+(i-(len(keys)-1)/2)*width,[configs[n][key] for n in labels],width,label=key)
        ax.set_xticks(x,labels);ax.set_ylabel(ylabel);ax.legend();save(fig,filename)
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for k,ax in enumerate(axes):
        bins=configs["E1"]["verbosity"]["bins"]
        ax.plot(range(5),[b["human_rates"][k] for b in bins],marker="o",color="black",label="Human")
        for name in labels:
            ax.plot(range(5),[b["mean_probabilities"][k] for b in configs[name]["verbosity"]["bins"]],marker=".",label=name)
        ax.set_title(NAMES[k]);ax.set_xticks(range(5),[b["bin"] for b in bins],rotation=30)
    axes[0].set_ylabel("Preference probability");axes[-1].legend(fontsize=7);save(fig,"verbosity")
    fig,axes=plt.subplots(2,3,figsize=(10,7))
    for name,ax in zip(labels,axes.flat):
        matrix=np.array(configs[name]["confusion"]);ax.imshow(matrix,cmap="Blues",vmin=0,vmax=max(np.max(configs[n]["confusion"]) for n in labels))
        for i in range(3):
            for j in range(3): ax.text(j,i,str(matrix[i,j]),ha="center",va="center")
        ax.set_title(name);ax.set_xticks(range(3),["A","B","Tie"]);ax.set_yticks(range(3),["A","B","Tie"]);ax.set(xlabel="Predicted",ylabel="Actual")
    save(fig,"confusion_matrices")
    fig,ax=plt.subplots(figsize=(8,4))
    names=list(results["comparisons"])
    for i,name in enumerate(names):
        p=results["comparisons"][name]["log_loss"];lo,hi=p["ci95"];v=p["difference"]
        ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt="o")
    ax.axvline(0,color="gray",linestyle="--");ax.set_yticks(range(len(names)),names);ax.set_xlabel("Paired log-loss difference (95% CI)");save(fig,"bootstrap_intervals")
    fig,ax=plt.subplots(figsize=(8,4))
    for i,key in enumerate(("median_ms","p95_ms")):
        ax.bar(x+(i-.5)*.36,[configs[n]["latency"][key] for n in labels],.36,label=key)
    ax.set_xticks(x,labels);ax.set_ylabel("Latency (ms / 8 comparisons)");ax.legend();save(fig,"latency")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("metrics","standard","augmented","execution","report"):
        parser.add_argument("--"+name,type=Path,required=True)
    process(parser.parse_args())



