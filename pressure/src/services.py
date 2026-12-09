"""Run closed-loop waves on one shared model, logging counter snapshots and all exit codes."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import urllib.request
from threading import Event,Thread

root=Path.cwd().resolve()
history=Path(os.getenv("HISTORY",root.parent/"agent_kv_lifecycle_20261208")).resolve()
src=Path(__file__).resolve().parent
sys.path.append(str(history/"src"))
import campaign as c
from controlled import reset_cache

c.env.update(HISTORY=str(history),CHAT_TEMPLATE=c.template,LLAMA=c.model,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",RAYON_NUM_THREADS="1")
c.url="http://127.0.0.1:19641"
c.env["SERVICE_URL"]="http://127.0.0.1:19642"

def metrics(address):
    data=urllib.request.urlopen(address+"/metrics",timeout=10).read().decode()
    return {line.split(" ",1)[0]:float(line.rsplit(" ",1)[-1]) for line in data.splitlines()
            if line.startswith("vllm:") and any(t in line.split("{",1)[0] for t in
              ("offload","prefix_cache","num_requests_","preemption","cache_usage","prompt_tokens","generation_tokens"))
            and not line.split("{",1)[0].endswith(("_created","_bucket"))}

def run(rep,mode,gpu,cpu,waves,observe,replay_from=None):
    label=f"v2-{mode}-g{gpu}-c{cpu}-r{rep}-o{observe}-"+".".join(f"{b}x{n}g{g}w{w}" for b,n,g,w in waves)
    series=root/"raw"/label
    series.mkdir(parents=True,exist_ok=True)
    if list(series.glob("*/done.json")):return
    c.free_gpu()
    out=series/str(time.time_ns());out.mkdir()
    from provenance import record
    record(out)
    args=[c.modern,"-m","vllm.entrypoints.openai.api_server","--host","127.0.0.1","--port","19641",
          "--model",c.model,"--served-model-name","llama-3.1-8b-base","--chat-template",c.template,"--dtype","bfloat16",
          "--kv-cache-memory-bytes",str(gpu*2**30),"--block-size","16","--max-num-seqs","128","--enable-prefix-caching",
          "--max-model-len",str(min(73728,max(73728 if any(n in (-1,-3,-4) for b,n,g,w in waves) else 8192,max(n for b,n,g,w in waves)+4096),gpu*8192-32)),
          "--max-num-batched-tokens","4096","--async-scheduling","--enable-request-id-headers","--generation-config","vllm",
          "--compilation-config",'{"cudagraph_capture_sizes":[1,2,4,8,16,32,48,64,96,128]}']
    gpu_only=mode in ("gpu","gpumatched")
    if not gpu_only:
        args+=["--kv-offloading-size",str(cpu),"--kv-offloading-backend","native"]
    if mode=="auto":
        i=args.index("--kv-cache-memory-bytes")
        del args[i:i+2]
    if replay_from:
        original=root/"raw"/replay_from
        failed=original if (original/"failure.json").exists() else next(original.glob("*/failure.json")).parent
        prior=json.loads((failed/"config.json").read_text())["args"]
        args[args.index("--max-model-len")+1]=prior[prior.index("--max-model-len")+1]
    if mode in ("budget","budget64","budget1024","canonical","mpdirect","adaptive"):
        conf={"canonical_layout":mode=="canonical"} if mode in ("canonical","mpdirect") else {"sync_load_budget_bytes":{"budget":256,"budget64":64,"budget1024":1024,"adaptive":1024}[mode]*2**20}
        args+=["--kv-transfer-config",json.dumps(dict(kv_connector="OffloadingConnector",kv_role="kv_both",kv_connector_extra_config=conf))]
        if mode in ("canonical","mpdirect"):args+=["--distributed-executor-backend","mp"]
    if mode in ("hot2","hot3","hotcap","hot2solo"):
        args+=["--kv-transfer-config",json.dumps(dict(kv_connector="OffloadingConnector",kv_role="kv_both",kv_connector_extra_config={"store_threshold":3 if mode=="hot3" else 2}))]
    ex={"PYTHONPATH":str(src)+":"+str(history/"src")}
    cascade_modes=("cascadebase","cascadecap","cascadeblock","cascadeblockcap","taillocal")
    if mode in cascade_modes:ex["PRESSURE_TAIL_PAGE"]="local" if mode=="taillocal" else "native"
    if mode in ("blockmajor","blockverify","cascadeblock","cascadeblockcap"):
        ex["VLLM_KV_CACHE_LAYOUT"]="BLHNC"
    if mode in ("cascadebase","cascadecap","taillocal"):ex["VLLM_KV_CACHE_LAYOUT"]="LBHNC"
    if mode=="gpumatched":ex["VLLM_KV_CACHE_LAYOUT"]="LBHNC"
    if mode=="blockverify":
        if not observe:raise ValueError("content checks require their own instrumented process")
        ex["KV_VERIFY_BYTES"]="1"
    if mode in ("blockmajor","blockverify","mpdirect","service48",*cascade_modes):
        ex["PRESSURE_LAYOUT_LOG"]=str(out)
    if mode=="limit2":args+=["--max-num-inflight-kv-loads","2"]
    if mode in ("ttl","ttlhigh"):ex["PRESSURE_TTL"]="1"
    if mode=="adaptive":ex["PRESSURE_ADAPTIVE"]="1"
    if mode=="early":
        channel=root/"private"/("notify-"+out.name)
        channel.mkdir(mode=0o700)
        ex.update(PRESSURE_NOTICE=str(channel),PRESSURE_NOTICE_LOG=str(out/"readiness.jsonl"))
    if mode=="counterfact":ex["PRESSURE_COUNTERFACT"]=str(out)
    if mode=="splitready":ex["PRESSURE_SPLIT_READY"]=str(out/"split-ready.jsonl")
    if mode in ("bytecap","bytecapnew","cascadecap","cascadeblockcap"):ex["PRESSURE_RESERVED_LIMIT"]=str(2*2**30)
    if mode in ("bytecapnew","cascadecap","cascadeblockcap"):ex["PRESSURE_ONLY_NEW"]="1"
    if (mode.startswith("pr") and mode[2:7].isdigit()) or mode=="hotcap":
        pr="70741" if mode=="hotcap" else mode[2:7]
        ex["PYTHONPATH"]=str(root/"private"/("import-"+pr))+":"+ex["PYTHONPATH"]
        ex.update(PRESSURE_RUNTIME_PROBE=str(out),PRESSURE_RUNTIME_PR=pr)
    if mode in ("pr65519","pr70741"):
        ex["VLLM_KV_OFFLOAD_MAX_LOAD_SUBMIT_DESCRIPTORS"]="128"
    if mode=="pr70741":ex["VLLM_KV_OFFLOAD_MAX_LOAD_INFLIGHT_DESCRIPTORS"]="512"
    if mode=="pr70741mid":
        ex.update(VLLM_KV_OFFLOAD_MAX_LOAD_SUBMIT_DESCRIPTORS="1024",VLLM_KV_OFFLOAD_MAX_LOAD_INFLIGHT_DESCRIPTORS="4096")
    if any(n==-2 for b,n,g,w in waves):
        ex["PRESSURE_IO"]=str(out)
        if mode in ("priority","readypriority"):ex["PRESSURE_PRIORITY"]="1"
        if mode in ("readynative","readypriority"):
            if not observe:raise ValueError("output readiness probes require a diagnostic process")
            ex["PRESSURE_OUTPUT_READY"]="1"
        if observe:ex["PRESSURE_PROFILE"]=str(root.parent/"stall_phase2_20261207/local/collector13.so")
    if observe:ex["KV_EVENT_DIR"]=str(out)
    if mode=="burstprofile":
        if not observe:raise ValueError("natural CUPTI windows require an observer process")
        ex["PRESSURE_BURST_LIB"]=str(root.parent/"stall_phase2_20261207/local/collector13.so")
    if observe and gpu<=24:ex["PRESSURE_CASCADE"]="1"
    if observe and mode in ("readnative","readnativerepair","read420","ttlhigh",*cascade_modes):
        ex.update(PRESSURE_CASCADE="1",PRESSURE_REUSE_EVICTIONS="1")
    if mode=="native" and observe and any(n==-3 for b,n,g,w in waves):ex["PRESSURE_EARLY_PROBE"]="1"
    if observe and mode in ("native","budget1024","pr69923","adaptive","early") and any(n==-3 for b,n,g,w in waves):
        ex["KV_CUPTI"]=str(root.parent/"stall_phase2_20261207/local/collector13.so")
        ex["KV_CUPTI_TARGET"]="J-1-8192-16-restore-donor0"
    if observe and mode=="pr69923":ex["PRESSURE_META"]="1"
    options={name:value for name,value in ex.items() if name.startswith(("VLLM_KV_OFFLOAD_","PRESSURE_")) and name not in ("PRESSURE_IO","PRESSURE_PROFILE","PRESSURE_COUNTERFACT","PRESSURE_NOTICE","PRESSURE_NOTICE_LOG","PRESSURE_RUNTIME_PROBE","PRESSURE_BURST_LIB","PRESSURE_LAYOUT_LOG")}
    if "VLLM_KV_CACHE_LAYOUT" in ex:options["VLLM_KV_CACHE_LAYOUT"]=ex["VLLM_KV_CACHE_LAYOUT"]
    if mode=="blockverify":options["KV_VERIFY_BYTES"]=True
    if mode=="burstprofile":options["natural_restore_profile"]=True
    if mode=="early":options["successful_native_notice_shortcut"]=True
    if mode=="splitready":options["PRESSURE_SPLIT_READY"]=True
    if mode in ("readnative","readnativerepair","read420"):
        options["model_client_read_timeout"]=420 if mode=="read420" else "workflow_default"
    if replay_from:
        options.update(replay_from=failed.name,relay_keepalive_seconds=0.75)
    if mode in ("service48repair","readnativerepair",*cascade_modes):
        options["relay_keepalive_seconds"]=0.75
    options["relay_connection_limit"]=100 if mode=="relay100" else 512
    (out/"config.json").write_text(json.dumps(dict(rep=rep,mode=mode,gpu=gpu,cpu=cpu,waves=waves,observe=observe,args=[str(x) for x in args],process_options=options)))
    if c.healthy(c.url+"/health") or c.healthy(c.env["SERVICE_URL"]+"/health"):raise RuntimeError("ports in use")
    server=c.spawn(args,out/"server.log",ex)
    proxy=None
    try:
        for i in range(720):
            if c.healthy(c.url+"/health"):break
            c.monitor(server);time.sleep(1)
        else:raise TimeoutError("model startup")
        import re
        startup=(out/"server.log").read_text(errors="replace")
        kv=re.search(r"GPU KV cache size: ([\d,]+) tokens",startup)
        layout=re.search(r"Using ([A-Z]+) KV cache layout\.",startup)
        if "VLLM_KV_CACHE_LAYOUT" in ex and (not layout or layout[1]!=ex["VLLM_KV_CACHE_LAYOUT"]):
            raise RuntimeError("startup did not confirm the requested GPU layout "+ex["VLLM_KV_CACHE_LAYOUT"])
        (out/"runtime.json").write_text(json.dumps(dict(kv_tokens=int(kv[1].replace(",","")) if kv else None,
            allocation="framework_default" if mode=="auto" else "explicit",graphs_full="CUDA graphs (FULL)" in startup,
            graphs_piecewise="CUDA graphs (PIECEWISE)" in startup,async_scheduling=True)))
        px={"KV_REFERENCE":"1"}
        if mode!="relay100":px["PRESSURE_WIDE_RELAY"]="1"
        if replay_from or mode in ("service48repair","readnativerepair",*cascade_modes):px["PRESSURE_SHORT_KEEPALIVE"]="1"
        proxy=c.spawn([c.modern,src/"relay.py",out/"requests.jsonl",c.url,19642],out/"proxy.log",px)
        for i in range(180):
            if c.healthy(c.env["SERVICE_URL"]+"/health"):break
            if proxy.poll() is not None:raise RuntimeError("relay died")
            time.sleep(.5)
        else:raise TimeoutError("relay startup")
        for b,n,g,w in waves:
            reset_cache(c.url,not gpu_only)
            dest=out/f"wave-{b}-{n}-{g}-{w}"
            dest.mkdir()
            (dest/"before.json").write_text(json.dumps(metrics(c.url)))
            if n==-2:
                cmd=[sys.executable,src/"foreground.py",c.url,dest,rep,2 if mode=="hostprofile" else int(observe)]
            elif n==-3:
                cmd=[sys.executable,src/"admissions.py",c.url,dest,rep,mode]
            elif n in (-1,-4):
                installed=next((c.base/"local/vlatest/lib").glob("python*/site-packages/vllm"))
                cmd=[sys.executable,src/"source_agent.py",c.url,installed,dest,b,rep,g]
                if n==-4:cmd.append("--structured")
            else:cmd=[c.agentpy,src/"clients.py",dest,b,n,rep,g,w]
            client_env={"PYTHONPATH":str(history/"src")} if n in (-2,-3) else {}
            if mode=="read420":client_env["PRESSURE_CLIENT_READ_SECONDS"]="420"
            client=c.spawn(cmd,dest/"launcher.log",client_env)
            try:
                deadline=time.monotonic()+(7200 if n in (-2,-3) else 2700)
                while client.poll() is None:
                    c.monitor(server)
                    if time.monotonic()>deadline:raise TimeoutError("closed-loop wave")
                    time.sleep(2)
                if client.returncode:raise RuntimeError("closed-loop client exit "+str(client.returncode))
            finally:c.stop(client)
            (dest/"after.json").write_text(json.dumps(metrics(c.url)))
        if mode=="gpumatched" and not observe and any(n==-4 for _,n,_,_ in waves):
            from admissions import calibrate
            calibrate(c.url,out,rep,lambda:c.monitor(server))
        (out/"done.json").write_text(json.dumps({"finished":time.time()}))
    except BaseException as e:
        (out/"failure.json").write_text(json.dumps({"error":repr(e)}));raise
    finally:
        if proxy:c.stop(proxy)
        c.stop(server,wait_workers=True)
if __name__=="__main__":
    import ast
    p=argparse.ArgumentParser();p.add_argument("rep",type=int);p.add_argument("mode");p.add_argument("gpu",type=int);p.add_argument("cpu",type=int);p.add_argument("observe",type=int);p.add_argument("waves")
    a=p.parse_args()
    run(a.rep,a.mode,a.gpu,a.cpu,ast.literal_eval(a.waves),a.observe)
