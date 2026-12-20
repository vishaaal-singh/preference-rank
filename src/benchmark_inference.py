"""Measure local single-comparison inference, using synthetic inputs only."""
import argparse
import json
from pathlib import Path
import platform
import threading
import time

import numpy as np
import psutil
import scipy
import sklearn
import torch
import transformers
from threadpoolctl import threadpool_limits

from src.inference import PreferenceRankEngine


def summarize(values):
    return {"median_ms":float(np.median(values)),"p95_ms":float(np.quantile(values,.95)),
            "samples_ms":[float(x) for x in values]}


def run(mode):
    torch.set_num_threads(2)
    process=psutil.Process()
    memory_before=psutil.virtual_memory()
    rss_before=process.memory_info().rss
    peak=[rss_before]
    stop=threading.Event()
    def monitor():
        while not stop.wait(.015):
            peak[0]=max(peak[0],process.memory_info().rss)
    sampler=threading.Thread(target=monitor,daemon=True)
    sampler.start()
    try:
        start=time.perf_counter()
        engine=PreferenceRankEngine(device="cpu")
        engine_seconds=time.perf_counter()-start
        inputs={
            "short":("Explain gravity.","Gravity attracts objects with mass.","Gravity is light."),
            "medium":("Explain code and its tradeoffs.","A loop repeats instructions. "*70,"A recursive function calls itself. "*65),
            "long":("Summarize two approaches.","The first approach uses a balanced search tree. "*500,
                    "The second approach uses a hash table and collision handling. "*450),
        }
        with threadpool_limits(limits=2):
            initial=engine.predict(*inputs["short"],mode=mode)
            load_seconds=sum(engine.loading_seconds.values())
            after_load=process.memory_info().rss
            ordinary="M3" if mode=="lightweight" else "E3"
            results={}
            for label,values in inputs.items():
                observations={}
                configurations=(("ordinary",ordinary),("symmetric",mode))
                for key,configuration in configurations:
                    for _ in range(3):
                        engine.predict(*values,mode=configuration)
                times={"ordinary":[],"symmetric":[]}
                last={}
                for repeat in range(10):
                    for key,configuration in (configurations if repeat%2==0 else configurations[::-1]):
                        result=engine.predict(*values,mode=configuration)
                        times[key].append(result.latency_ms)
                        last[key]=result
                for key in times:
                    observations[key]=summarize(times[key])
                    observations[key]["truncation"]=last[key].truncation
                results[label]={"characters":sum(map(len,values)),**observations,
                                "symmetric_overhead_ratio":observations["symmetric"]["median_ms"]/observations["ordinary"]["median_ms"]}
        return {"mode":mode,"device":"cpu","engine_initialization_seconds":engine_seconds,
                "model_loading_seconds":load_seconds,"first_prediction_ms":initial.latency_ms,
                "rss_before_mib":rss_before/2**20,"rss_after_load_mib":after_load/2**20,
                "rss_sampled_peak_mib":max(peak[0],process.memory_info().rss)/2**20,
                "system_memory_total_gib":memory_before.total/2**30,
                "system_memory_available_before_gib":memory_before.available/2**30,
                "gpu_memory_usage":None,"cuda_available":torch.cuda.is_available(),"cpu_threads":2,
                "warmups":3,"timed_iterations":10,"timing_includes_preprocessing":True,
                "software":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,
                            "sklearn":sklearn.__version__,"torch":torch.__version__,"transformers":transformers.__version__},
                "hardware":{"processor":platform.processor(),"logical_cpu_count":psutil.cpu_count(),
                            "physical_cpu_count":psutil.cpu_count(logical=False),"platform":platform.platform()},
                "cases":results}
    finally:
        stop.set()
        sampler.join()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("lightweight","contextual"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=run(args.mode)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

