"""Reanalyze a pinned, matched vLLM H100 experiment. All inherited inputs are content-addressed."""
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path
import numpy as np
from collections import defaultdict

BASE="7f74416d96aff5635bc4dec14c7af6d5855634a3"
DIR=Path(__file__).resolve().parent
raw=DIR/"raw";raw.mkdir(exist_ok=True)
sources={}
def read(name):
    b=subprocess.check_output(["git","show",f"{BASE}:{name}"],cwd=DIR)
    sources[name]=hashlib.sha256(b).hexdigest()
    return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))
def out(name,rows):
    with (raw/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    blocks=[]
    for precision,model in [("bf16","llama"),("fp8","llamafp8")]:
        for block in range(3):
            rows=read(f"phase2/raw/{model}_native_normal_{block}/requests.csv")
            groups=defaultdict(list)
            for r in rows:groups[(int(r["B"]),int(r["L"]),int(r["rep"]))].append(r)
            for (b,l,rep),rs in groups.items():
                assert len(rs)==b
                def med(metric):return float(np.median([metric(r) for r in rs]))
                blocks.append(dict(precision=precision,block=block,batch=b,length=l,rep=rep,output=int(rs[0]["tokens"]),
                    wave_ms=(max(int(r["end"]) for r in rs)-min(int(r["start"]) for r in rs))/1e6,
                    ttft_ms=med(lambda r:(int(r["first"])-int(r["start"]))/1e6),
                    tpot_ms=med(lambda r:(int(r["last"])-int(r["first"]))/(1e6*(int(r["tokens"])-1)))))
    out("d_vllm_waves.csv",blocks)
    family=[r for r in read("study/tables/phase_family_trials.csv") if r["model"] in ("fp8","llama") and r["work"]=="independent"]
    out("d_phase.csv",family)
    counters=[r for r in read("study/tables/whole_forward_trials.csv") if r["model"] in ("fp8","llama") and r["phase"] in ("prefill","decode")]
    out("d_forward.csv",counters)
    groups=defaultdict(list)
    for r in read("study/tables/time_partitions.csv"):
        if r["model"] in ("llama","fp8") and r["work"]=="independent":groups[(r["model"],r["block"])].append(r)
    bounds=[]
    for (model,block),rs in groups.items():
        t=int(rs[0]["wave_ns"]);assert abs(sum(int(r["ns"]) for r in rs)-t)<50
        for target,cats in [("scale",{"quantize/scale"}),("vector",{"quantize/scale","norm/fused norm","activation","embedding/rope/index"})]:
            exclusive=sum(int(r["ns"]) for r in rs if r["family"] in cats)
            overlap=sum(int(r["ns"]) for r in rs if r["family"]=="overlap")
            bounds.append(dict(model=model,block=block,target=target,wave_ns=t,exclusive_ns=exclusive,overlap_ns=overlap,
                exclusive_pct=100*exclusive/t,optimistic_ceiling=1/(1-(exclusive+overlap)/t)))
    out("d_bounds.csv",bounds)
    (raw/"d_parent_sources.json").write_text(json.dumps(dict(commit=BASE,sha256=sources),indent=2))
if __name__=="__main__":main()
