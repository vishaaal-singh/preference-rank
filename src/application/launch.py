"""Start and supervise two loopback-only processes; clean up on interruption."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import httpx


def await_ready(process,url,seconds=90):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        if process.poll() is not None:
            raise RuntimeError("A local application process exited during startup")
        try:
            with httpx.Client(timeout=2,trust_env=False) as client:
                if client.get(url).status_code==200:
                    return
        except httpx.RequestError:
            pass
        time.sleep(.5)
    raise RuntimeError("Local application startup timed out")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--api-port",type=int,default=8000)
    parser.add_argument("--ui-port",type=int,default=7860)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    children=[]
    env=dict(os.environ,GRADIO_ANALYTICS_ENABLED="False",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    try:
        backend=subprocess.Popen([sys.executable,"-B","-m","uvicorn","src.application.api:app",
                                  "--host","127.0.0.1","--port",str(args.api_port),"--workers","1","--no-access-log"],cwd=root,env=env)
        children.append(backend)
        await_ready(backend,f"http://127.0.0.1:{args.api_port}/health")
        frontend=subprocess.Popen([sys.executable,"-B","-m","src.application.frontend","--port",str(args.ui_port),
                                   "--api-port",str(args.api_port)],cwd=root,env=env)
        children.append(frontend)
        await_ready(frontend,f"http://127.0.0.1:{args.ui_port}/")
        print(f"PreferenceRank: http://127.0.0.1:{args.ui_port} | API docs: http://127.0.0.1:{args.api_port}/docs",flush=True)
        while all(p.poll() is None for p in children):
            time.sleep(.5)
        raise RuntimeError("A local service stopped unexpectedly")
    except KeyboardInterrupt:
        print("Stopping local services...",flush=True)
    finally:
        for process in reversed(children):
            if process.poll() is None:
                process.terminate()
        for process in reversed(children):
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__=="__main__":
    main()
