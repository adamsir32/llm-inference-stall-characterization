"""Plot one complete observed live wave and count unique cached pages reachable from paused sessions."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser();parser.add_argument("--raw",type=Path,default=Path("raw"))
a=parser.parse_args()
root=Path(__file__).resolve().parents[1];tables=root/"tables";fig=root/"figures"
def read(name):
    f=tables/(name+".csv.gz")
    if not f.exists():return []
    with gzip.open(f,"rt",encoding="utf8") as data:return list(csv.DictReader(data))
timeline=read("timeline");sessions=read("live_sessions");http=read("live_requests")
pools=read("pool")
sizes=defaultdict(set)
for j in read("jobs"):
    if int(j["cpu_chunks"]) and int(j["bytes"]):
        sizes[j["run"]].add(int(j["bytes"])/int(j["cpu_chunks"]))
for p in pools:
    observed=sizes[p["run"]]
    scale=2**21 if p["pool"]=="batch" else int(next(iter(observed))) if len(observed)==1 else None
    p["unit_bytes"]=scale
    p["used_bytes"]=int(p["used"])*scale if scale is not None else None
    p["capacity_bytes"]=int(p["capacity"])*scale if scale is not None else None
if pools:
    with gzip.open(tables/"pool_bytes.csv.gz","wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=pools[0]);w.writeheader();w.writerows(pools)
groups=defaultdict(list)
for r in sessions:groups[r["run"],r["wave"]].append(r)
retention=[]
for (run,wave),rows in groups.items():
    folder=a.raw/run
    ridmap={key:r["sid"] for r in http if (r["run"],r["wave"])==(run,wave) for key in r["engine_ids"].split("|") if key}
    if not ridmap:continue
    lo=min(int(r["start"]) for r in rows);hi=max(int(r["end"]) for r in rows)
    points=[]
    for s in timeline:
        if (s["run"],s["wave"])==(run,wave) and s["kind"]=="tool":
            points.extend([(int(s["start"]),"tool",s["sid"],1),(int(s["end"]),"tool",s["sid"],-1)])
    for f in folder.glob("engine-*.jsonl"):
        with f.open() as data:
            for line in data:
                e=json.loads(line);t=e["t"]
                if not lo<=t<=hi:continue
                if e["kind"]=="release" and e["rid"] in ridmap and "cached" in e:
                    points.append((t,"release",ridmap[e["rid"]],e["cached"]))
                if e["kind"]=="batch" and e["evicted"]:points.append((t,"evict","",e["evicted"]))
    held=defaultdict(set);waiting=defaultdict(int);previous=None
    for t,kind,sid,val in sorted(points,key=lambda p:p[0]):
        if kind=="release":held[sid].update(val)
        elif kind=="evict":
            for pages in held.values():pages.difference_update(val)
        else:waiting[sid]+=val
        pages=set()
        for s,n in waiting.items():
            if n:pages.update(held[s])
        state=(sum(v>0 for v in waiting.values()),len(pages))
        if state!=previous:
            retention.append(dict(run=run,wave=wave,t=t,tool_sessions=state[0],distinct_retained_pages=state[1],
                                  reachable_MiB=state[1]*2))
            previous=state
if retention:
    with gzip.open(tables/"tool_cache.csv.gz","wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=retention[0]);w.writeheader();w.writerows(retention)
eligible=[k for k in groups if any(t["run"]==k[0] and t["wave"]==k[1] for t in retention)]
def plot_wave(case,filename):
    rows=groups[case];t0=min(int(r["start"]) for r in rows);t1=max(int(r["end"]) for r in rows)
    def sec(t):return (int(t)-t0)/1e9
    ids={r["sid"]:i for i,r in enumerate(rows)}
    plot,axes=plt.subplots(4,1,figsize=(11,8.6),sharex=True,gridspec_kw={"height_ratios":[1.8,1,1,1]})
    colors={"session":"#dbdad8","llm":"#28738c","tool":"#ce903b","async_restore":"#bd455b"}
    for kind,col in colors.items():
        used=False
        for r in timeline:
            if (r["run"],r["wave"])!=case or r["kind"]!=kind:continue
            y=ids[r["sid"]];offset={"session":0,"llm":0,"tool":.19,"async_restore":-.19}[kind]
            axes[0].barh(y+offset,sec(r["end"])-sec(r["start"]),left=sec(r["start"]),height=.34 if kind=="session" else .18,color=col,label=None if used else kind)
            used=True
    axes[0].set(yticks=list(ids.values()),yticklabels=[r["agent"]+" "+str(i+1) for i,r in enumerate(rows)])
    axes[0].legend(ncol=4,fontsize=8);axes[0].set_title("Shared service | "+case[0].split("/")[0]+" | "+case[1])
    members={key:r["sid"] for r in http if (r["run"],r["wave"])==case for key in r["engine_ids"].split("|") if key}
    batches=[r for r in read("physical_batches") if r["run"]==case[0] and t0<=int(r["t"])<=t1]
    for cat,col in (("prefill","#a05c39"),("decode","#356284")):
        dots=[(sec(b["t"]),ids[members[k]]) for b in batches for k in json.loads(b[cat+"_json"]) if k in members]
        if dots:axes[1].scatter(*zip(*dots),s=3,color=col,label=cat)
    axes[1].set_ylabel("Batch admission");axes[1].set_yticks(list(ids.values()),[str(i+1) for i in ids.values()])
    axes[1].legend(ncol=2,fontsize=8)
    pool=[r for r in pools if r["run"]==case[0] and t0<=int(r["t"])<=t1 and r["used_bytes"] is not None]
    for kind,label in [("batch","GPU referenced"),("cpu_pool","CPU occupied")]:
        vals=[r for r in pool if r["pool"]==kind]
        if vals:axes[2].step([sec(r["t"]) for r in vals],[r["used_bytes"]/2**30 for r in vals],where="post",label=label)
    axes[2].set_ylabel("KV in use (GiB)");axes[2].legend()
    vals=[r for r in retention if (r["run"],r["wave"])==case]
    axes[3].step([sec(r["t"]) for r in vals],[r["reachable_MiB"] for r in vals],where="post",color="#9b6230")
    axes[3].set(ylabel="Tool-session cached MiB",xlabel="Seconds since first session start")
    plot.tight_layout();plot.savefig(fig/filename,dpi=170);plt.close(plot)
if eligible:
    baseline=min(eligible,key=lambda k:(len(groups[k])!=4,"native-36G" not in k[0],k))
    plot_wave(baseline,"live_wave.png")
    restores=[k for k in eligible if any(int(r["returns_with_load"]) for r in groups[k])]
    if restores:
        loaded=min(restores,key=lambda k:(len(groups[k])!=8,-sum(int(r["returns_with_load"]) for r in groups[k]),k))
        plot_wave(loaded,"live_restore_wave.png")
