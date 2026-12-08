"""Collect matched profiled and unprofiled operator windows under the same ownership gate."""
from pathlib import Path
from run_suite import benchmark,attempt,run,root,src,env
if not any(p.stat().st_size>256 for p in (root/"raw/cupti").glob("*/*/activities.csv")):
    env["KV_CUPTI"]=str(root.parent/"stall_phase2_20261207/local/collector13.so")
    attempt("cupti-repeat",run,"cupti-repeat",0,True,"native",8,[],True)
    env.pop("KV_CUPTI")
for rep in range(3):
    attempt("layout",benchmark,f"layout-r{rep}",[root/"private/bin/layout",rep])
    if rep==0 or any((root/"raw"/"canonical-8G-r0-obs1").glob("*/done.json")):
        canonical=f"canonical-8G-r{rep}-obs{int(rep==0)}"
        attempt(canonical,run,canonical,rep,rep==0,"canonical",8,[],True)
    ctx_label=f"reference-36G-r{rep}-obs1"
    attempt(ctx_label,run,ctx_label,rep,True,"native",36,[4],False,False,[1024,4096,8192,16384,32768])
    label=f"resident-1G-wait-r{rep}-obs0"
    attempt(label,run,label,rep,False,"resident",1,[4,8],False,True)
    io_label=f"writeback-8G-r{rep}-obs{int(rep==0)}"
    if rep==0:
        env["KV_CUPTI"]=str(root.parent/"stall_phase2_20261207/local/collector13.so")
        env["KV_CUPTI_TARGET"]="io-0-0ms-restore-donor0"
    attempt(io_label,run,io_label,rep,rep==0,"native",8,[],False,False,(),True)
    env.pop("KV_CUPTI",None)
    env.pop("KV_CUPTI_TARGET",None)
cmd=[Path.home()/"lujunqi/.venv-vllm/bin/python",src/"operators.py",3,"@OUT@/operators.csv","focus"]
attempt("operators-focus",benchmark,"operators-focus",cmd)
nsys=["/usr/local/cuda/bin/nsys","profile","--sample=none","--cpuctxsw=none","--trace=cuda,nvtx",
      "--cuda-graph-trace=node","--gpu-metrics-devices=0","--gpu-metrics-frequency=10000"]
attempt("operators-nsys",benchmark,"operators-nsys",nsys+["-o","@OUT@/operators",*cmd])
