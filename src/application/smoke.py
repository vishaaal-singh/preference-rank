"""Bounded live smoke test and local HTTP timing (run against a fresh launcher)."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import time

import httpx
import numpy as np

SAMPLE={"prompt":"Explain gravity in one sentence.","response_a":"Gravity attracts objects with mass.",
        "response_b":"Gravity is a type of light."}


def run(api_port,ui_port):
    base=f"http://127.0.0.1:{api_port}"
    def request(mode):
        with httpx.Client(timeout=120,trust_env=False) as client:
            start=time.perf_counter()
            response=client.post(base+"/predict",json={**SAMPLE,"mode":mode,"include_pair":True})
            elapsed=(time.perf_counter()-start)*1000
            response.raise_for_status()
            result=response.json()
            assert abs(sum(result["probabilities"])-1)<1e-6 and result["final_order_discrepancy"]<1e-12
            return elapsed,result
    with httpx.Client(trust_env=False) as client:
        initial=client.get(base+"/health").json()
        assert initial["loaded_artifacts"]==[], "Cold benchmark requires a fresh backend"
        assert client.get(f"http://127.0.0.1:{ui_port}/").status_code==200
    metrics={}
    for mode in ("lightweight","contextual"):
        cold,result=request(mode)
        times=[request(mode)[0] for _ in range(5)]
        metrics[mode]={"cold_http_ms":cold,"cold_engine_ms":result["latency_ms"],"warm_http_samples_ms":times,
                       "warm_median_ms":float(np.median(times)),"warm_p95_ms":float(np.quantile(times,.95)),
                       "probabilities":result["probabilities"],"configuration":result["configuration"],"final_tv":result["final_order_discrepancy"]}
    started=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        requests=list(pool.map(request,["lightweight","contextual","lightweight"]))
    elapsed=time.perf_counter()-started
    with httpx.Client(timeout=120,trust_env=False) as client:
        compared=client.post(base+"/compare",json={**SAMPLE,"modes":["lightweight","contextual"]})
        compared.raise_for_status()
        assert len(compared.json()["results"])==2
        assert len(client.get(base+"/research/results").json()["held_out"]["leaderboard"])==16
        assert client.get(base+"/openapi.json").status_code==200
        health=client.get(base+"/health").json()
        assert set(health["loaded_artifacts"])=={"m3","augmented"}
    return {"api_latency":metrics,"concurrent_smoke":{"requests":3,"workers":3,"elapsed_seconds":elapsed,
                                                    "request_ms":[r[0] for r in requests],"all_successful":True},
            "initial_health":initial,"final_health":health,"comparison_endpoint":True,"research_endpoint":True,
            "ui_http_status":200,"method":"Loopback HTTP; first request per mode in fresh backend; five sequential warm requests, three concurrent mixed requests. Cold model loads included."}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--api-port",type=int,default=8000)
    parser.add_argument("--ui-port",type=int,default=7860)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=run(args.api_port,args.ui_port)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
