"""Compute service-level statistics using only observed request and job joins."""
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
from statistics import mean, median, stdev
import math
import re

root=Path(__file__).resolve().parents[1]
tables=root/"tables"
def read(name):
    path=tables/(name+".csv.gz")
    if not path.exists():return []
    with gzip.open(path,"rt",encoding="utf8") as f:return list(csv.DictReader(f))
def save(name,rows):
    if rows:
        with (tables/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def groups(rows,keys):
    bins=defaultdict(list)
    for r in rows:bins[tuple(r[k] for k in keys)].append(r)
    return bins
def delta(a,b):
    if a and b:return (int(b)-int(a))/1e6
def bounds(vals):
    if len(vals)!=3:return None,None
    err=4.30265273*stdev(vals)/math.sqrt(3)
    return mean(vals)-err,mean(vals)+err
def setting(run):
    return re.sub(r"-r\d+-obs\d","",run.split("/")[0])
def obs(run):
    return re.match(r"native-\d+G-r\d+-obs1/",run)
sessions=read("live_sessions");requests=read("live_requests");jobs=read("jobs");frag=read("fragments")
byid=defaultdict(list)
for j in jobs:
    if j["h2d"]=="True":byid[j["run"],j["rid"]].append(j)
perjob=defaultdict(list)
for f in frag:perjob[f["run"],f["job"]].append(f)
full=[];fs=Counter()
for req in requests:
    if not (obs(req["run"]) or req["run"].startswith("reference-")):continue
    for rid in req["engine_ids"].split("|"):
        for j in byid[req["run"],rid]:
            kept=req["temporal_return"]=="True"
            for f in perjob[j["run"],j["job"]]:
                fs[setting(j["run"]),kept,int(f["size"])]+=int(f["entries"])
            full.append(dict(setting=setting(req["run"]),run=req["run"],wave=req["wave"],agent=req["agent"],sid=req["sid"],
                 rid=rid,job=j["job"],temporal_return=kept,same_branch=req["same_branch_return"],
                 tool_to_http_ms=delta(req["tool_end"],req["start"]),http_to_engine_ms=delta(req["start"],req["engine_arrival"]),
                 cpu_load_tokens=req["external_tokens"],gpu_hit_tokens=req["local_tokens"],bytes=int(j["bytes"]),
                 entries=int(j["entries"]),prep_ms=int(j["prep_ns"])/1e6,prep_thread_ms=int(j["prep_thread_ns"])/1e6,
                 submit_ms=delta(j["submit_start"],j["submit_end"]),submit_thread_ms=float(j["submit_thread_ns"] or 0)/1e6,
                 submit_start=j["submit_start"],worker_polled_ns=j["poll_t"],gpu_event_ms=j["event_ms"],poll_to_worker_ms=delta(j["poll_t"],j["worker_notice"]),
                 worker_to_scheduler_ms=delta(j["worker_notice"],j["scheduler_notice"]),
                 scheduler_to_batch_ms=delta(j["scheduler_notice"],j["following_admission"]),first_content_ms=req["ttft_ms"],
                 worker_ok=j["ok"]))
save("agent_restore_jobs",full)
save("agent_fragment_sizes",[dict(setting=s,temporal_return=k,fragment_B=size,entries=n,bytes=size*n) for (s,k,size),n in sorted(fs.items())])
requests_by=groups(requests,["run","wave"])
jobs_by=groups(full,["run","wave"])
tool_cache=groups(read("tool_cache"),["run","wave"])
concurrent=groups(read("concurrency"),["run","wave"])
roll=[]
for (run,wave),v in groups(sessions,["run","wave"]).items():
    if not obs(run):continue
    requests_here=requests_by[run,wave];j=jobs_by.get((run,wave),[]);ret=[e for e in j if e["temporal_return"]]
    c=concurrent.get((run,wave),[]);cache=tool_cache.get((run,wave),[])
    times=sorted(int(e["submit_start"]) for e in ret if e["submit_start"])
    gaps=[(b-a)/1e6 for a,b in zip(times,times[1:])]
    known=[r for r in requests_here if r["temporal_return"]=="True" and r["source_observed"]=="True"]
    roll.append(dict(setting=setting(run),run=run,wave=wave,sessions=len(v),requests=len(requests_here),
          candidates=sum(int(x["temporal_returns"]) for x in v),observed=len(known),
          returns_loaded=sum(int(r["restore_jobs"] or 0)>0 for r in known),return_H2D_jobs=len(ret),
          return_H2D_bytes=sum(e["bytes"] for e in ret),all_agent_H2D_jobs=len(j),all_agent_H2D_bytes=sum(e["bytes"] for e in j),
          gpu_local_tokens_at_return=sum(int(r["local_tokens"] or 0) for r in known),
          cpu_external_tokens_at_return=sum(int(r["external_tokens"] or 0) for r in known),
          cpu_bytes_min=min((e["bytes"] for e in ret),default=None),cpu_bytes_max=max((e["bytes"] for e in ret),default=None),
          consecutive_job_gaps=len(gaps),gaps_within_5ms=sum(g<=5 for g in gaps),
          max_llm=max((int(e["llm"]) for e in c),default=None),max_tool=max((int(e["tool"]) for e in c),default=None),
          max_async_wait=max((int(e["kv"]) for e in c),default=None),
          max_tool_reachable_MiB=max((int(e["reachable_MiB"]) for e in cache),default=None),
          union_async_wait_ms=sum(float(x["async_worker_to_admit_union_ms"]) for x in v),total_session_ms=sum(float(x["tct_ms"]) for x in v),
          success=sum(s["success"]=="True" for s in v)))
save("agent_wave_exposure",roll)
adjacent=[]
for (run,wave),items in jobs_by.items():
    ordered=sorted((j for j in items if j["temporal_return"]),key=lambda j:int(j["submit_start"]))
    for left,right in zip(ordered,ordered[1:]):
        a,b=int(left["bytes"]),int(right["bytes"])
        adjacent.append(dict(setting=left["setting"],run=run,wave=wave,previous_job=left["job"],next_job=right["job"],
            previous_MiB=a/2**20,next_MiB=b/2**20,submit_gap_ms=(int(right["submit_start"])-int(left["submit_start"]))/1e6,
            twofold_smaller=b*2<=a,next_submit_before_previous_polled=int(right["submit_start"])<int(left["worker_polled_ns"]) if left["worker_polled_ns"] else None))
save("natural_return_neighbors",adjacent)
# Compare the same client workloads across sibling independent server starts.
byshape=defaultdict(lambda:defaultdict(list))
for s in sessions:
    label=s["run"].split("/")[0]
    m=re.fullmatch(r"(native-\d+G)-r(\d+)-obs([01])",label)
    if m:byshape[m[1],m[2],s["wave"],s["agent"]][m[3]].append(float(s["tct_ms"]))
pert=[]
for (cfg,rep,wave,agent),arms in byshape.items():
    if set(arms)!={"0","1"}:continue
    normal,observed=map(median,(arms["0"],arms["1"]))
    pert.append(dict(setting=cfg,rep=rep,wave=wave,agent=agent,sessions=len(arms["0"]),normal_tct_ms=normal,
                observed_tct_ms=observed,delta_pct=100*(observed/normal-1)))
save("instrumentation",pert)
reqs=groups(requests,["run","wave","sid"])
same=defaultdict(dict)
for s in sessions:
    m=re.fullmatch(r"(native|resident)-(\d+)G(-wait)?-r(\d+)-obs0",s["run"].split("/")[0])
    if not m:continue
    items=reqs.get((s["run"],s["wave"],s["sid"]),[])
    signature=Counter((r["prompt_sha"],r["output_sha"]) for r in items)
    same[m[2],m[4],s["wave"],s["slot"]][m[1]]=(s,signature)
comp=[]
for (cap,rep,wave,slot),arms in sorted(same.items()):
    if set(arms)!={"native","resident"}:continue
    (n,ns),(g,gs)=arms["native"],arms["resident"]
    comp.append(dict(cap_GiB=cap,rep=rep,wave=wave,slot=slot,agent=n["agent"],
             native_requests=sum(ns.values()),gpu_only_requests=sum(gs.values()),
             equal_trajectory=ns==gs and bool(ns),native_tct_ms=n["tct_ms"],gpu_only_tct_ms=g["tct_ms"],
             native_minus_gpu_only_ms=float(n["tct_ms"])-float(g["tct_ms"])))
save("offload_vs_gpu_only",comp)
pairs=read("paired")
grouped=defaultdict(lambda:defaultdict(list))
for r in pairs:
    run=r["run"]
    if "obs0/" not in run or r["exact_restore"]!="True" or r["donor_output_match"]!="True" or r["peer_output_match"]!="True":continue
    for k in ("wave_ms","peer_last_ms","median_peer_itl_ms","max_peer_itl_ms","donor_ttft_ms","throughput"):
        if r[k]:grouped[setting(run),r["B"],r["background"],r["config"],k][r["rep"]].append(float(r[k]))
intervals=[]
for keys,byrep in sorted(grouped.items()):
    v=[median(x) for x in byrep.values()]
    lo,hi=bounds(v)
    intervals.append(dict(zip(("setting","B","background","config","metric"),keys),processes=len(v),median=median(v),mean=mean(v),
                      ci95_lo=lo,ci95_hi=hi))
save("matched_service_deltas",intervals)
print(len(full),"agent H2D jobs",len(roll),"waves",len(pert),"observer controls",len(intervals),"service estimates")
