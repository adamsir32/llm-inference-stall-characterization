"""Run each process tree only on an empty GPU. Recheck occupied GPUs every 1800 s."""
import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess as sp
import sys
import threading
import time
import urllib.request

root=Path.cwd().resolve()
src=Path(__file__).resolve().parent
raw=root/"raw"
raw.mkdir(exist_ok=True)
env=os.environ.copy()
base=Path(env.get("PHASE1",root.parent/"inference_stalls_v1"))
modern=base/"local/vlatest/bin/python"
agentpy=Path(env.get("AGENT_PY",Path.home()/"lujunqi/.venv-bench/bin/python"))
mini_py=Path(env.get("MINI_PY",agentpy))
toolkit=base/"local/toolkit/usr/local/cuda-13.0"
compat=base/"local/compat/usr/local/cuda-13.0/compat"
agent_src=Path(env["AGENT_SOURCE"]) if env.get("AGENT_SOURCE") else next(root.parent.glob("h100_fine_grained_agent_*"))
env.update(OMP_NUM_THREADS="1",HF_HUB_OFFLINE="1",VLLM_NO_USAGE_STATS="1",PYTHONDONTWRITEBYTECODE="1",
           AGENT_SOURCE=str(agent_src),CUDA_HOME=str(toolkit),CUDA_PATH=str(toolkit),
           PATH=f"{toolkit}/bin:"+env["PATH"],LD_LIBRARY_PATH=f"{compat}:{toolkit}/targets/x86_64-linux/lib:"+env.get("LD_LIBRARY_PATH",""),
           VLLM_SERVER_DEV_MODE="1",VLLM_ENABLE_V1_MULTIPROCESSING="1")
url="http://127.0.0.1:19417"
env["SERVICE_URL"]="http://127.0.0.1:19418"
model=env.get("LLAMA","/data/zhiyuan/llama-3.1-8b")
template=env.get("CHAT_TEMPLATE",str(Path.home()/"lujunqi/react-base.jinja"))

def foreign(owned=()):
    active=sp.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True)
    other=[]
    for pid in [int(i) for i in active.split()]:
        k=pid
        while k>1 and k not in owned:
            try:k=int(Path(f"/proc/{k}/stat").read_text().rsplit(")",1)[1].split()[1])
            except FileNotFoundError:break
        if k not in owned:other.append(pid)
    return other

def free_gpu():
    while True:
        others=foreign()
        with (raw/"gpu_gate.jsonl").open("a") as f:
            f.write(json.dumps(dict(unix=time.time(),other=others))+"\n")
        if not others:return
        time.sleep(1800)

def stop(p,wait_workers=False):
    # Multiprocess workers can retain CUDA contexts briefly after the API parent exits.
    # Capture its descendants' birth times before stopping the server, protecting PID reuse.
    identities={}
    if wait_workers:
        stack=[p.pid]
        while stack:
            parent=stack.pop()
            try:children=Path(f"/proc/{parent}/task/{parent}/children").read_text().split()
            except FileNotFoundError:continue
            for child in map(int,children):
                try:fields=Path(f"/proc/{child}/stat").read_text().rsplit(")",1)[1].split()
                except FileNotFoundError:continue
                identities[child]=fields[19];stack.append(child)
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(timeout=25)
        except sp.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()
    deadline=time.monotonic()+30
    while identities and time.monotonic()<deadline:
        for child,birth in list(identities.items()):
            try:fields=Path(f"/proc/{child}/stat").read_text().rsplit(")",1)[1].split()
            except FileNotFoundError:fields=[]
            if not fields or fields[0]=="Z" or fields[19]!=birth:identities.pop(child)
        if identities:time.sleep(.25)
def spawn(cmd,log,extra=None):
    with log.open("x") as f:
        return sp.Popen(list(map(str,cmd)),stdout=f,stderr=sp.STDOUT,env=dict(env,**(extra or {})),start_new_session=True)
def healthy(address):
    try:
        with urllib.request.urlopen(address,timeout=1) as r:return r.status==200
    except OSError:return False
def monitor(server,workers=()):
    if server.poll() is not None:raise RuntimeError("server exited "+str(server.returncode))
    others=foreign((server.pid,))
    if others:
        with (raw/"gpu_gate.jsonl").open("a") as f:
            f.write(json.dumps(dict(unix=time.time(),other=others,phase="interrupted"))+"\n")
        raise InterruptedError("foreign GPU process appeared")
def agents(out,server,proxy,B,wait,rep,context=0):
    folder=out/(f"wave-{B}-wait{wait}"+(f"-ctx{context}" if context else ""))
    folder.mkdir()
    release=folder/"release"
    # The real sessions have independent state; each model request goes to one server.
    tasks=["react","lats","mini"]
    procs=[]
    try:
        for j in range(B):
            family=tasks[(j+rep)%3]
            dest=folder/f"{family}-{j}"
            p=spawn([mini_py if family=="mini" else agentpy,src/"agent.py",family,(j+rep)%6,dest,release,"--wait-ms",wait,"--context",context],
                    folder/f"client-{j}.log")
            procs.append((p,dest))
        deadline=time.monotonic()+240
        while not all((d/"ready").exists() for _,d in procs):
            if any(p.poll() is not None for p,d in procs) or time.monotonic()>deadline:
                raise RuntimeError("client startup "+str(folder))
            monitor(server)
            time.sleep(1)
        release.touch()
        deadline=time.monotonic()+600
        while any(p.poll() is None for p,d in procs):
            if time.monotonic()>deadline:raise TimeoutError("agent wave")
            monitor(server)
            time.sleep(2)
        codes=[p.returncode for p,d in procs]
        (folder/"exit.json").write_text(json.dumps(codes))
        if any(codes):raise RuntimeError("client exit "+str(codes))
    finally:
        for p,d in procs:stop(p)

def run(label,rep,observe,mode,cap,batches,controlled=False,delayed=False,contexts=(),writeback=False,alignment=False):
    series=raw/label
    series.mkdir(exist_ok=True)
    if any(series.glob("*/done.json")):return
    free_gpu()
    out=series/str(time.time_ns());out.mkdir()
    args=[modern,"-m","vllm.entrypoints.openai.api_server","--host","127.0.0.1","--port","19417",
        "--model",model,"--chat-template",template,"--served-model-name","llama-3.1-8b-base","--dtype","bfloat16",
        "--max-model-len",str(min(40960 if contexts else 32832,cap*8192-128)),"--enable-prefix-caching","--max-num-seqs","48",
        "--max-num-batched-tokens","2048","--kv-cache-memory-bytes",str(cap*2**30),"--block-size","16",
        "--enable-request-id-headers","--generation-config","vllm","--compilation-config",
        '{"cudagraph_capture_sizes":[1,2,4,8,16,32,48]}']
    if mode in ("native","budget","canonical"):
        args+=["--kv-offloading-size","8","--kv-offloading-backend","native"]
    if mode=="budget":
        args+=["--kv-transfer-config",json.dumps(dict(kv_connector="OffloadingConnector",kv_role="kv_both",
                  kv_connector_extra_config={"sync_load_budget_bytes":2**30}))]
    if mode=="canonical":
        args+=["--distributed-executor-backend","mp","--kv-transfer-config",json.dumps(dict(
            kv_connector="OffloadingConnector",kv_role="kv_both",kv_connector_extra_config={"canonical_layout":True}))]
    ex={"PYTHONPATH":str(src)+":"+env.get("PYTHONPATH","")}
    if observe:ex["KV_EVENT_DIR"]=str(out)
    if healthy(url+"/health") or healthy(env["SERVICE_URL"]+"/health"):raise RuntimeError("test port occupied")
    (out/"config.json").write_text(json.dumps(dict(args=list(map(str,args)),mode=mode,rep=rep,cap=cap,observe=observe)))
    server=spawn(args,out/"server.log",ex)
    proxy=None
    try:
        for _ in range(600):
            if healthy(url+"/health"):break
            monitor(server)
            time.sleep(1)
        else:raise TimeoutError("vllm startup")
        pxenv={"KV_REFERENCE":"1","LLAMA":model,"CHAT_TEMPLATE":template} if contexts else {}
        proxy=spawn([modern,src/"proxy.py",out/"requests.jsonl",url,19418],out/"proxy.log",pxenv)
        for _ in range(100 if contexts else 30):
            if healthy(env["SERVICE_URL"]+"/health"):break
            time.sleep(.3)
        else:raise RuntimeError("proxy startup")
        for B in batches:
            from controlled import reset_cache
            reset_cache(url,mode in ("native","budget","canonical"))
            for context in (contexts or [0]):
                if context:reset_cache(url,mode in ("native","budget"))
                agents(out,server,proxy,B,100 if delayed else 0,rep,context)
        if controlled or writeback or alignment:
            from controlled import run as admission
            from batch_controls import run as vary_batch
            def controls():
                if alignment:
                    from alignment import run as check_alignment
                    check_alignment(url,out,rep,mode)
                    return
                if writeback:
                    from mixed_io import run as exercise_writer
                    exercise_writer(url,out,rep)
                    return
                admission(url,out,rep,rep==0 and cap>=8)
                if label not in ("byte-check","cupti"):
                    vary_batch(url,out,rep)
            with cf.ThreadPoolExecutor(1) as pool:
                future=pool.submit(controls)
                while not future.done():
                    try:monitor(server)
                    except BaseException:
                        stop(server)
                        raise
                    time.sleep(1)
                future.result()
        (out/"done.json").write_text(json.dumps(dict(completed=time.time())))
    finally:
        if proxy:stop(proxy)
        stop(server,wait_workers=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    if args.smoke:run("smoke",0,True,"native",4,[4])
    else:
        for rep in range(3):
            cases=[("native",8,[1,4,8,16],False),("native",2,[4,8,16],False),("native",1,[4,8],True),
                   ("resident",8,[4,8],False),("resident",1,[4,8],False),("budget",8,[],False)]
            random.Random(778+rep).shuffle(cases)
            for mode,cap,B,delay in cases:
                for observe in ([False,True] if mode=="native" and cap in (8,1,2) else [False]):
                    name=f"{mode}-{cap}G-r{rep}-obs{int(observe)}"
                    run(name,rep,observe,mode,cap,B,cap==8 and mode in ("native","budget"),delay)
