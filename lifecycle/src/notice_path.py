"""Classify elapsed notice-to-receipt intervals using observed scheduling activity on the same host."""
from collections import defaultdict
import csv,gzip,json
from pathlib import Path
from statistics import median
root=Path(__file__).resolve().parents[1]
path=root/"tables/jobs.csv.gz"
with gzip.open(path,"rt",encoding="utf8") as f:jobs=list(csv.DictReader(f))
bins=defaultdict(list)
for j in jobs:
    if j["h2d"]=="True" and j["worker_notice"] and j["scheduler_notice"]:bins[j["run"]].append(j)
out=[]
for tag,js in bins.items():
    events=[]
    for file in (root/"raw"/tag).glob("engine-*.jsonl"):
        with file.open(encoding="utf8") as f:
            for e in map(json.loads,f):
                if e["kind"] in ("batch","execute"):events.append(e)
    for j in js:
        l,h=int(j["worker_notice"]),int(j["scheduler_notice"])
        if h<l:continue
        times={};counts={}
        for kind in ("execute","batch"):
            windows=sorted((max(l,e["start"]),min(h,e["end"])) for e in events if e["kind"]==kind and e["start"]<h and l<e["end"])
            counts[kind]=len(windows);last=l;total=0
            for s,e in windows:
                total+=max(0,e-max(s,last));last=max(last,e)
            times[kind]=total/1e6
        out.append(dict(run=tag,job=j["job"],rid=j["rid"],MiB=int(j["bytes"])/2**20,
                  worker_to_scheduler_ms=(h-l)/1e6,scheduler_calls_touched=counts["batch"],
                  scheduler_wall_union_ms=times["batch"],worker_executes_touched=counts["execute"],
                  worker_execute_wall_union_ms=times["execute"],scheduler_receipt_to_next_admission_ms=(int(j["following_admission"])-h)/1e6 if j["following_admission"] else None))
if out:
    with gzip.open(root/"tables/notification_activity.csv.gz","wt",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    print(len(out),"notices",median(r["scheduler_calls_touched"] for r in out),"overlapping nonempty scheduler calls")
