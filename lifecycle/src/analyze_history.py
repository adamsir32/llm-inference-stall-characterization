"""Recompute exposure and the matched admission tradeoff without combining distinct runs."""
import csv
import itertools
from collections import defaultdict
from pathlib import Path
from statistics import mean,median,stdev
from math import sqrt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
history=root/"raw/history"; phase=root.parent/"phase2/tables"
tables=root/"tables";figures=root/"figures"
for path in (tables,figures):path.mkdir(exist_ok=True)
def read(p):
    with p.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def write(name,rows):
    with (tables/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def group(rows,keys):
    d=defaultdict(list)
    for row in rows:d[tuple(row[k] for k in keys)].append(row)
    return d
def ci3(first,second):
    assert len(first)==len(second)==3
    # Use t(2) conservatively for two independent groups of three restart medians.
    width=4.30265273*sqrt((stdev(first)**2+stdev(second)**2)/3)
    estimate=mean(first)-mean(second)
    return estimate-width,estimate+width
spans=group(read(history/"spans.csv"),["session"])
summary=read(history/"sessions.csv")
exposure=[]
for r in summary:
    rows=spans[r["session_id"],]
    llm=sorted((int(e["start_ns"]),int(e["end_ns"])) for e in rows if e["kind"]=="llm")
    tools=sorted((int(e["start_ns"]),int(e["end_ns"])) for e in rows if e["kind"]=="tool")
    if not llm:continue
    # Multiple tool returns feeding the same physical call count only once.
    starts=sorted({a for a,b in llm})
    adjacent={next((s for s in starts if s>=b),None) for a,b in tools}-{None}
    cuts=sorted({x for pair in llm+tools for x in pair})
    exclusive=overlap=0
    for a,b in zip(cuts,cuts[1:]):
        computing=any(x<=a<y for x,y in llm)
        tooling=any(x<=a<y for x,y in tools)
        if tooling and computing:overlap+=b-a
        if tooling and not computing:exclusive+=b-a
    exposure.append(dict(session=r["session_id"],agent=r["agent"],campaign=r["campaign"],phase=r["phase"],
                         task=r["task_id"],success=r["success"],llm_calls=len(llm),tool_calls=len(tools),
                         temporal_returns=len(adjacent),tool_exclusive_ms=exclusive/1e6,tool_and_llm_ms=overlap/1e6,
                         session_ms=float(r["tct_session_ms"]),cached_tokens=r["cached_tokens"],input_tokens=r["input_tokens"]))
write("historical_exposure.csv",exposure)
# Use the original timing block, repetition, phase and order keys to match policies.
rows=read(phase/"restore_wave_trials.csv")
cases=group(rows,["B","L","D","phase"])
tradeoff=[]
for setting,items in cases.items():
    vals={}
    for key,v in group(items,["policy","arm","block"]).items():
        vals[key]={k:median(float(x[k]) for x in v) for k in ("agent_ms","wave_ms","donor_ttft_ms","last_peer_ms")}
    for metric in ("agent_ms","wave_ms","donor_ttft_ms","last_peer_ms"):
        diffs=[vals["native","restore",str(i)][metric]-vals["budget","restore",str(i)][metric] for i in range(3)]
        # These block indices identify independent restarts per policy, not randomized matched hardware states.
        lo,hi=ci3(*[[vals[policy,"restore",str(i)][metric] for i in range(3)] for policy in ("native","budget")])
        tradeoff.append(dict(B=setting[0],L=setting[1],D=setting[2],phase=setting[3],metric=metric,
                             block0=diffs[0],block1=diffs[1],block2=diffs[2],mean_ms=mean(diffs),
                             ci95_low_ms=lo,ci95_high_ms=hi))
write("historical_budget.csv",tradeoff)
ops=read(history/"operator_kick.csv")
matrix=[];labels=[]
families=["qkv","attention","o_proj","gate_up","down_proj","rmsnorm_fused","kv_write","silu"]
for (B,L),items in sorted(group(ops,["B","L"]).items(),key=lambda x:int(x[0][0])):
    by={(r["op"],r["policy"]):float(r["us"]) for r in items}
    matrix.append([100*(by[o,"phasebulk"]/by[o,"sham"]-1) if (o,"sham") in by else np.nan for o in families])
    labels.append(f"B{B} × {L}")
fig,ax=plt.subplots(figsize=(9,2.9));m=np.array(matrix)
im=ax.imshow(m,aspect="auto",cmap="RdBu_r",vmin=-15,vmax=15)
ax.set(xticks=range(len(families)),xticklabels=["QKV","Attention","O proj.","Gate/Up","Down","RMSNorm","KV write","SiLU"],yticks=range(len(labels)),yticklabels=labels,
       title="4 GiB H2D submitted after model body | kernel duration change (%)")
for i,j in itertools.product(range(len(labels)),range(len(families))):
    if np.isfinite(m[i,j]):ax.text(j,i,f"{m[i,j]:+.1f}",ha="center",va="center",fontsize=9)
fig.colorbar(im,ax=ax,label="%");fig.tight_layout();fig.savefig(figures/"historical_operators.png",dpi=160);plt.close(fig)
for (agent,),v in group(exposure,["agent"]).items():
    print(agent,len(v),sum(r["llm_calls"] for r in v),sum(r["temporal_returns"] for r in v),sum(r["tool_calls"] for r in v),
          round(median(r["tool_exclusive_ms"] for r in v),3))
