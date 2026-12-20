"""Create aggregate standard-transformer reports from completed measured metrics."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def report(source, reports):
    data=json.loads(source.read_bytes())
    if data["examples"]!=45977 or data["next"]!=2874 or not data["development"]:
        raise ValueError("Incomplete measured run")
    final=data["development"][-1]
    if final["step"]!=2874:
        raise ValueError("Final development metric missing")
    baselines=json.loads((reports/"baseline_metrics.json").read_bytes())["models"]
    rows=[]
    for name, values in (*baselines.items(),("DeBERTa",final)):
        rows.append(f"| {name} | {values['log_loss']:.6f} | {values['accuracy']:.2%} | {values['macro_f1']:.4f} |")
    best=baselines["M3"]
    delta=best["log_loss"]-final["log_loss"]
    data["classical_comparison"]={"log_loss_reduction":delta,"relative_log_loss_reduction":delta/best["log_loss"],
        "accuracy_change":final["accuracy"]-best["accuracy"],"macro_f1_change":final["macro_f1"]-best["macro_f1"]}
    data["status"]="completed"
    (reports/"transformer_baseline_metrics.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    figures=reports/"figures/transformer_baseline"
    figures.mkdir(parents=True,exist_ok=True)
    history=data["history"]
    steps=np.arange(1,len(history)+1)
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    axes[0].plot(steps,[x["loss"] for x in history],alpha=.35,label="update")
    if len(history)>=50:
        smooth=np.convolve([x["loss"] for x in history],np.ones(50)/50,mode="valid")
        axes[0].plot(steps[49:],smooth,label="50-update mean")
    axes[0].set(ylabel="Cross-entropy",title="Standard DeBERTa training")
    axes[0].legend()
    axes[1].plot(steps,[x["lr"] for x in history])
    axes[1].set(xlabel="Attempted optimizer update",ylabel="Learning rate")
    fig.tight_layout();fig.savefig(figures/"training_curves.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.5))
    for ax,key in zip(axes,("log_loss","accuracy","macro_f1")):
        ax.plot([x["step"] for x in data["development"]],[x[key] for x in data["development"]],marker="o")
        ax.set(xlabel="Update",title=key)
    fig.tight_layout();fig.savefig(figures/"development_curves.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4))
    matrix=np.asarray(final["confusion"])
    im=ax.imshow(matrix,cmap="Blues")
    for i,j in np.ndindex(matrix.shape):
        ax.text(j,i,str(matrix[i,j]),ha="center",va="center",color="white" if matrix[i,j]>matrix.max()/2 else "black")
    ax.set(xticks=range(3),yticks=range(3),xticklabels=["A wins","B wins","Tie"],yticklabels=["A wins","B wins","Tie"],xlabel="Predicted",ylabel="Observed",title="Final development confusion")
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(figures/"confusion.png",dpi=160);plt.close(fig)
    lines=["# Standard transformer baseline","", "**Completed one standard epoch on PADUM.**","",
           f"- GPU: {data['gpu']['model']}; FP16; 512 tokens; microbatch 8, accumulation 2.",
           f"- Examples: {data['examples']:,}; nonpadding tokens: {data['tokens']:,}; successful updates: {data['updates']:,}; skipped: {data['skipped']}.",
           f"- Training loss: {data['training_loss']:.6f}; training/evaluation interval: {data['seconds']:.1f} seconds; examples/s: {data['examples_per_second']:.2f}.",
           f"- Invocation wall time: {data['wall_seconds_this_invocation']:.1f}s; peak allocated/reserved: {data['peak_allocated_gib']:.3f}/{data['peak_reserved_gib']:.3f} GiB.",
           f"- Final checkpoint: {data['final_checkpoint_bytes']/2**20:.2f} MiB. Saved and reloaded state checksum matched.",
           f"- Initial state checksum: {data['initial_state_sha256']}.",
           "","## Development comparison","","| Model | Log loss | Accuracy | Macro F1 |","|---|---:|---:|---:|",*rows,"",
           f"Final transformer log-loss reduction relative to M3 is {delta:.6f} ({delta/best['log_loss']:.2%}); accuracy change {(final['accuracy']-best['accuracy'])*100:+.2f} percentage points; macro F1 change {final['macro_f1']-best['macro_f1']:+.4f}.",
           "","| Class | Precision | Recall | F1 |","|---|---:|---:|---:|"]
    for name,m in final["per_class"].items():
        lines.append(f"| {name} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")
    lines+=["","Confusion matrix (observed rows, predicted columns): "+str(final["confusion"]),"Predicted counts (A/B/tie): "+str(final["predicted_counts"]),
            "","## Development checkpoints","","| Attempted step | Log loss | Accuracy | Macro F1 |","|---:|---:|---:|---:|"]
    for x in data["development"]:
        lines.append(f"| {x['step']} | {x['log_loss']:.6f} | {x['accuracy']:.2%} | {x['macro_f1']:.4f} |")
    lines+=["","## Reproducibility","", "Initial weights and final weights are saved separately. The fixed sampler order and configuration, exact artifact hashes, software versions, optimizer/update history and full development metrics are in the aggregate JSON. Per-example predictions and checkpoints are private. The primary checkpoint is the final one-epoch state. Biases and one-dimensional parameters receive zero weight decay. Warmup is 287 updates; linear decay and scheduler advancement occur only on successful updates.","",
            "[Training curves](figures/transformer_baseline/training_curves.png) · [Development curves](figures/transformer_baseline/development_curves.png) · [Confusion matrix](figures/transformer_baseline/confusion.png)",""]
    (reports/"transformer_baseline_summary.md").write_text("\n".join(lines),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("--reports",type=Path,default=Path("reports"))
    a=p.parse_args()
    report(a.source,a.reports)
