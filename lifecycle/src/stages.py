"""Join client, scheduler, worker and measured device timestamps without summing concurrent phases."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
root=Path(__file__).resolve().parents[1];raw=root/"raw";tables=root/"tables"
def rows(name):
    path=tables/name
    if not path.exists():return []
    with (gzip.open if name.endswith(".gz") else open)(path,"rt",encoding="utf8") as f:return list(csv.DictReader(f))
req={}
for r in rows("live_requests.csv.gz"):
    for k in filter(None,r["engine_ids"].split("|")):req[r["run"],k]=r
cu={(r["run"],r["job"]):r for r in rows("live_cupti.csv") if r["byte_match"]=="True"}
out=[]
groups=defaultdict(list)
for r in rows("jobs.csv.gz"):
    if r["h2d"]=="True" and r["rid"]:groups[r["run"]].append(r)
for tag,jobs in groups.items():
    folder=raw/tag;events=defaultdict(list)
    for p in folder.glob("engine-*.jsonl"):
        with p.open(encoding="utf8") as f:
            for e in map(json.loads,f):
                if "rid" in e and e["kind"] in ("lookup","alloc","engine_arrival","gpu_hit"):events[e["rid"]].append(e)
    client={}
    path=folder/"controlled.jsonl"
    if path.exists():
        for w in map(json.loads,path.open()):
            for d in w["donors"]:client[d["id"]]=(w,d)
    for j in jobs:
        rid=j["rid"];k=(tag,j["job"]);api=cu.get(k,{});r=req.get((tag,rid),{})
        w,d=next(((w,d) for tok,(w,d) in client.items() if tok in rid),({},{}))
        sub=int(j["submit_start"]);ev=events[rid]
        def first(kind):return min((e for e in ev if e["kind"]==kind and e["t"]<=sub),key=lambda e:e["t"],default={})
        # Select the latest positive external lookup before this submission.
        lookup=max((e for e in ev if e["kind"]=="lookup" and (e.get("external_tokens") or 0)>0 and e["end"]<=sub),key=lambda e:e["end"],default={})
        alloc=next((e for e in sorted(ev,key=lambda e:e["t"]) if e["kind"]=="alloc" and lookup.get("end",-1)<=e["end"]<=sub),{})
        def point_ms(key):return int(r["start"])+round(float(r[key])*1e6) if r.get(key) else None
        entry=dict(run=tag,job=j["job"],rid=rid,scope="workflow" if r else "controlled_donor" if d else "other",
             agent=r.get("agent"),temporal_return=r.get("temporal_return"),tool_return_ns=r.get("tool_end") or w.get("tool_return"),
             http_arrival=r.get("start") or d.get("arr"),engine_arrival=first("engine_arrival").get("t"),
             gpu_prefix_query_observed=first("gpu_hit").get("t"),external_lookup_start=lookup.get("start"),external_lookup_end=lookup.get("end"),
             external_lookup_thread_ns=lookup.get("thread_ns"),gpu_alloc_begin=alloc.get("start"),gpu_alloc_end=alloc.get("end"),
             gpu_alloc_thread_ns=alloc.get("thread_ns"),cpu_list_wall_ns=j["prep_ns"],cpu_list_thread_ns=j["prep_thread_ns"],
             submit_begin=j["submit_start"],submit_end=j["submit_end"],submit_thread_ns=j["submit_thread_ns"],
             logical_gpu_blocks=j["gpu_blocks"],cpu_chunks=j["cpu_chunks"],software_entries=j["entries"],bytes=j["bytes"],
             cuda_copy_calls=api.get("correlated_copy_calls"),cupti_copy_activities=api.get("copy_activities"),
             hardware_descriptors="unknown",first_h2d=api.get("first_h2d"),last_h2d=api.get("last_h2d"),event_ms=j["event_ms"],
             worker_polled=j["poll_t"],worker_notice=j["worker_notice"],scheduler_notice=j["scheduler_notice"],
             admitted=j["following_admission"],first_batch_attention=api.get("attention_ns"),
             first_token_or_http_content=point_ms("ttft_ms") or (d["pub"][0][1] if d else None))
        out.append(entry)
if out:
    with gzip.open(tables/"restore_stages.csv.gz","wt",encoding="utf8",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=out[0]);wr.writeheader();wr.writerows(out)
print(len(out),"request-owned H2D chains")
