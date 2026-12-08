"""Collect matched profiled and unprofiled operator windows under the same ownership gate."""
from pathlib import Path
from run_suite import benchmark,attempt,run,root,src
for rep in range(3):
    ctx_label=f"reference-36G-r{rep}-obs1"
    attempt(ctx_label,run,ctx_label,rep,True,"native",36,[4],False,False,[1024,4096,8192,16384,32768])
    label=f"resident-1G-wait-r{rep}-obs0"
    attempt(label,run,label,rep,False,"resident",1,[4,8],False,True)
cmd=[Path.home()/"lujunqi/.venv-vllm/bin/python",src/"operators.py",3,"@OUT@/operators.csv","focus"]
attempt("operators-focus",benchmark,"operators-focus",cmd)
nsys=["/usr/local/cuda/bin/nsys","profile","--sample=none","--cpuctxsw=none","--trace=cuda,nvtx",
      "--cuda-graph-trace=node","--gpu-metrics-devices=0","--gpu-metrics-frequency=10000"]
attempt("operators-nsys",benchmark,"operators-nsys",nsys+["-o","@OUT@/operators",*cmd])
