"""Expose only whitelisted, aggregate research metrics."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def load_results(root=ROOT):
    def data(name):
        return json.loads((root/"reports"/f"{name}.json").read_bytes())
    final=data("final_evaluation_metrics")
    dev=data("bias_metrics")
    cal=data("calibration_metrics")
    bench=data("deployment_benchmark")
    fields=("log_loss","accuracy","macro_f1","ece","brier","swap_consistency","mean_tv")
    def row(value):
        return {k:value[k] for k in fields if k in value}
    def intervals(source):
        return {name:{kind:{"difference":value["difference"],"ci95":value["ci95"]}
                      for kind,value in measures.items() if kind in ("log_loss","tv")}
                for name,measures in source.items()}
    return {
        "held_out":{"count":5747,"leaderboard":{k:row(v) for k,v in final["metrics"].items()},
                    "bootstrap":intervals(final["comparisons"]),
                    "verbosity":{k:{field:v["verbosity"][field] for field in
                                     ("human_decisive_unequal_count","human_longer_win_rate",
                                      "model_longer_win_same_subset","mean_longer_probability_unequal")}
                                 for k,v in final["metrics"].items()}},
        "development":{"count":4022,"ablation":{k:row(v) for k,v in dev["configurations"].items()}},
        "calibration":{"count":1724,"models":{k:{"before":row(v["before"]),"after":row(v["after"]),
                         "temperature":v["fit"]["temperature"] if v["fit"] else None}
                         for k,v in cal["models"].items()}},
        "local_cpu":{k:{"loading_seconds":v["model_loading_seconds"],"first_prediction_ms":v["first_prediction_ms"],
                        "peak_rss_mib":v["rss_sampled_peak_mib"],
                        "cases":{label:{"median_ms":c["symmetric"]["median_ms"],"p95_ms":c["symmetric"]["p95_ms"]}
                                 for label,c in v["cases"].items()}}
                     for k,v in bench["benchmark"].items()},
        "limitations":["Human preference estimates do not establish factual correctness.",
                       "Symmetric probability averaging guarantees order equivariance; fairness is broader.",
                       "One training seed; paired group-bootstrap intervals measure evaluation-sample uncertainty.",
                       "Verbosity associations are observational. CPU timing is local and single-comparison."],
    }
