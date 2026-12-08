"""Join byte-matched historical KV jobs to driver APIs, kernel unions and consumer timestamps."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parents[2]
root=base/"lifecycle";phase=base/"phase2"
def read(path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf8") as f:return list(csv.DictReader(f))
def merged(intervals):
    out=[]
    for a,b in sorted(intervals):
        if b<=a:continue
        if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(out[-1][1],b))
        else:out.append((a,b))
    return out
matches=read(phase/"tables/physical_copies.csv");chains=read(phase/"tables/restore_events.csv")
metrics=[]
for m in matches:
    if int(m["matched_h2d_bytes"])!=int(m["expected_bytes"]):continue
    path=phase/"raw"/("restore_"+m["policy"]+"_cupti_"+m["block"])
    if (phase/"raw"/(path.name+"_mapped")).exists():path=path.with_name(path.name+"_mapped")
    d=read(path/"activities.csv.gz")
    anchors=read(path/"anchors.csv")
    best=min(anchors,key=lambda r:int(r["hi"])-int(r["lo"]))
    offset=(int(best["lo"])+int(best["hi"]))//2-int(best["cupti"])
    chain=next(c for c in chains if all(c[k]==m[k] for k in ("policy","kind","block","B","L","D","phase","arm","rep","rid")))
    wave=next(w for w in json.loads((path/"waves.json").read_text()) if all(str(w[k])==m[k] for k in ("B","L","D","phase","arm","rep")))
    job=next(e for e in wave["events"] if e["name"]=="submitted" and e["rid"]==m["job"])
    inside=[r for r in d if r["kind"] in ("driver","runtime") and job["before"]<=int(r["start"])+offset<=job["t"]]
    api_by_corr=defaultdict(list)
    for a in inside:api_by_corr[a["corr"]].append(a)
    copies=[r for r in d if r["kind"]=="copy" and r["name"]=="1" and r["corr"] in api_by_corr]
    assert sum(int(c["bytes"]) for c in copies)==int(m["expected_bytes"])
    apis=[a for a in inside if any(c["corr"]==a["corr"] for c in copies)]
    physical=merged((int(r["start"]),int(r["end"])) for r in copies)
    first,last=physical[0][0],physical[-1][1]
    assert last+offset==int(chain["physical_marker"])
    busy=sum(b-a for a,b in physical)
    kernels=merged((max(a,int(k["start"])),min(b,int(k["end"]))) for a,b in physical for k in d if k["kind"]=="kernel" and int(k["start"])<b and int(k["end"])>a)
    overlap=sum(b-a for a,b in kernels)
    api0=min(int(x["start"]) for x in apis);api1=max(int(x["end"]) for x in apis)
    active_api=sum(b-a for a,b in merged((int(x["start"]),int(x["end"])) for x in apis))
    first_token=min(t for rid,n,t in wave["pub"] if rid==m["rid"])
    timepoints=dict(tool_return=wave["agent"]["tool_end"],arrival=wave["arrival"],handler_start=job["before"],
                  api_start=api0+offset,api_end=api1+offset,h2d_first=first+offset,h2d_last=last+offset,
                  worker_poll=int(chain["worker_poll"]) if chain["worker_poll"] else None,
                  worker_notice=int(chain["worker_notice"]) if chain["worker_notice"] else None,
                  scheduler_receipt=int(chain["receipt"]) if chain["receipt"] else None,admit=int(chain["schedule_return"]),
                  attention=int(chain["first_attention"]),first_token=first_token)
    times={k+"_ms":(v-wave["arrival"])/1e6 if v is not None else None for k,v in timepoints.items()}
    metrics.append(dict(policy=m["policy"],block=m["block"],size_MiB=int(m["expected_bytes"])/2**20,job=m["job"],
                 copy_apis=len(apis),api_names="|".join(sorted(set(x["name"] for x in apis))),cupTI_memcopies=len(copies),
                 calls_in_handler_window=len(inside),api_wall_union_ms=active_api/1e6,handler_pre_api_ms=(api0+offset-job["before"])/1e6,
                 signed_api_end_to_start_ms=(first-api1)/1e6,copy_busy_ms=busy/1e6,copy_gaps_ms=(last-first-busy)/1e6,
                 device_GBs=int(m["expected_bytes"])/(last-first),compute_overlap_ms=overlap/1e6,compute_overlap_pct=100*overlap/busy,
                 unmatched_to_attention_ms=(int(chain["first_attention"])-last-offset)/1e6,**times))
def dump(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
dump(root/"tables/historical_job_chain.csv",metrics)
cols=("handler_pre_api_ms","api_wall_union_ms","signed_api_end_to_start_ms","copy_busy_ms","device_GBs","compute_overlap_ms","compute_overlap_pct",
      "unmatched_to_attention_ms","first_token_ms")
groups=defaultdict(list)
for r in metrics:groups[r["policy"],r["size_MiB"]].append(r)
stats=[]
for (p,size),v in sorted(groups.items()):
    rec=dict(policy=p,size_MiB=size,processes=len(v))
    for col in cols:rec[col]=median(r[col] for r in v)
    stats.append(rec)
dump(root/"tables/historical_job_summary.csv",stats)
fig,ax=plt.subplots(figsize=(10,4.5))
for y,(p,size) in enumerate(sorted(groups)):
    r=sorted(groups[p,size],key=lambda x:x["first_token_ms"])[len(groups[p,size])//2]
    for j,(a,b,col,lab) in enumerate([("api_start_ms","api_end_ms","#b05f2c","CUDA driver API"),("h2d_first_ms","h2d_last_ms","#37879d","H2D activity")]):
        ax.barh(y+.08*j,r[b]-r[a],left=r[a],height=.18,color=col,label=lab if y==0 else None)
    for k,s,c,lab in [("admit_ms","^","#714d99","Admission"),("attention_ms","X","#344a4a","First attention"),("first_token_ms","o","#26363c","First token")]:
        ax.scatter(r[k],y-.14,marker=s,color=c,s=45,label=lab if y==0 else None)
ax.set(yticks=range(len(groups)),yticklabels=[f"{p} | {int(size)} MiB" for p,size in sorted(groups)],
       xlabel="Time after restore request arrival (ms)",title="One observed job per condition | median TTFT trace")
ax.legend(ncol=3,fontsize=8);ax.grid(axis="x",alpha=.2);fig.tight_layout();fig.savefig(root/"figures/historical_chain.png",dpi=170)
print(*stats,sep="\n")
