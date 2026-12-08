"""Sequentially run independent trials. Preserve failed attempts and continue other families."""
from pathlib import Path
import json
import os
import subprocess
import time
from campaign import raw, env, root, src, free_gpu, foreign, run, stop, modern

def benchmark(label, command):
    path=raw/label
    path.mkdir(exist_ok=True)
    if any(path.glob("*/done.json")):return
    free_gpu()
    out=path/str(time.time_ns());out.mkdir()
    cmd=[str(x).replace("@OUT@",str(out)) for x in command]
    (out/"command.json").write_text(json.dumps(cmd))
    with (out/"stdout.csv").open("x") as data,(out/"stderr.log").open("x") as log:
        p=subprocess.Popen(cmd,stdout=data,stderr=log,env=env,start_new_session=True)
        try:
            while p.poll() is None:
                if foreign((p.pid,)):raise InterruptedError("foreign GPU process")
                time.sleep(1)
            if p.returncode:raise RuntimeError(f"{label}: rc={p.returncode}")
            (out/"done.json").write_text(json.dumps(dict(finished=time.time())))
        finally:stop(p)

def attempt(label,fn,*args):
    while True:
        try:
            fn(*args)
            return
        except InterruptedError:
            time.sleep(1800)
        except Exception as e:
            import traceback
            with (raw/"failures.jsonl").open("a") as f:
                f.write(json.dumps(dict(label=label,t=time.time(),error=repr(e),trace=traceback.format_exc()))+"\n")
            return

if __name__=="__main__":
    # Let the existing half-hourly watch reach its next scheduled observation first.
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--after",type=int,default=0)
    options=parser.parse_args()
    time.sleep(max(0,options.after-time.time()))
    for rep in range(3):
        # Alternate suite order across independent processes.
        real=[("native",36,[1,4,8,16] if rep else [1,4,8,16,32],False,False),
              ("native",8,[4,8],False,True),
              ("native",2,[4,8,16],False,False),("native",1,[4,8],True,False),
              ("resident",8,[4,8],False,False),("resident",1,[4,8],False,False),
              ("budget",8,[],False,True)]
        import random
        random.Random(404+rep).shuffle(real)
        if rep==0:
            attempt("smoke",run,"smoke",0,True,"native",4,[4])
        attempt("dma",benchmark,f"dma-r{rep}",[root/"private/bin/dma",rep])
        attempt("prequeue",benchmark,f"prequeue-r{rep}",[root/"private/bin/prequeue",rep])
        attempt("operators",benchmark,f"operators-r{rep}",[Path.home()/"lujunqi/.venv-vllm/bin/python",src/"operators.py",rep,"@OUT@/operators.csv"])
        for mode,cap,B,delay,ctrl in real:
            for obs in ([True,False] if mode=="native" else [False]):
                name=f"{mode}-{cap}G-r{rep}-obs{int(obs)}"
                attempt(name,run,name,rep,obs,mode,cap,B,ctrl,delay)
    env["KV_CUPTI"]=str(root.parent/"stall_phase2_20261207/local/collector13.so")
    attempt("cupti",run,"cupti",0,True,"native",8,[4],True)
    env.pop("KV_CUPTI")
    env["KV_VERIFY_BYTES"]="1"
    attempt("byte-check",run,"byte-check",0,True,"native",8,[],True)
    attempt("dma-focus",benchmark,"dma-focus",[root/"private/bin/dma",0,"focus"])
    attempt("dma-nsys",benchmark,"dma-nsys",["/usr/local/cuda/bin/nsys","profile","--sample=none","--cpuctxsw=none",
            "--trace=cuda,nvtx","--cuda-graph-trace=node","--gpu-metrics-devices=0","--gpu-metrics-frequency=10000",
            "-o","@OUT@/dma",root/"private/bin/dma",0,"focus"])
    (raw/"queue-exit.json").write_text(json.dumps(dict(end=time.time())))
