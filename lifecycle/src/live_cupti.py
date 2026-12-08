"""Associate driver events, copy execution and attention in a real serving process by job and CUPTI correlation."""
import argparse
import csv
import gzip
import json
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument("--raw",type=Path,default=Path("raw"))
a=p.parse_args();root=Path(__file__).resolve().parents[1]
def union(parts):
    result=[]
    for start,end in sorted(parts):
        if end<=start:continue
        if result and start<=result[-1][1]:result[-1]=(result[-1][0],max(end,result[-1][1]))
        else:result.append((start,end))
    return result
result=[]
for folder in a.raw.glob("*/*/cupti-*"):
    anchors=folder/"anchors.csv";activity=folder/"activities.csv"
    if not anchors.exists() or not activity.exists():continue
    with anchors.open() as f:clocks=list(csv.DictReader(f))
    if not clocks:continue
    best=min(clocks,key=lambda r:int(r["hi"])-int(r["lo"]))
    offset=(int(best["hi"])+int(best["lo"]))//2-int(best["cupti"])
    with activity.open() as f:acts=list(csv.DictReader(f))
    for x in acts:x["s"]=int(x["start"])+offset;x["e"]=int(x["end"])+offset
    pid=folder.name.removeprefix("cupti-")
    events=[json.loads(l) for l in (folder.parent/("engine-"+pid+".jsonl")).read_text().splitlines()]
    owners={e["job"]:e for e in events if e["kind"]=="load_job"}
    apis=[x for x in acts if x["kind"] in ("runtime","driver")]
    kernels=[x for x in acts if x["kind"]=="kernel"]
    for sub in (e for e in events if e["kind"]=="submit" and e["h2d"]):
        job=sub["job"]
        if job not in owners:continue
        rid=owners[job]["rid"]
        inside={x["corr"] for x in apis if sub["start"]<=x["s"]<=sub["end"]}
        copies=[x for x in acts if x["kind"]=="copy" and x["name"]=="1" and x["corr"] in inside]
        volume=sum(int(x["bytes"]) for x in copies);expected=sum(int(k)*n for k,n in sub["sizes"].items())
        if not copies:continue
        cs={x["corr"] for x in copies}
        linked=[x for x in apis if x["corr"] in cs]
        if not linked:continue
        intervals=union((x["s"],x["e"]) for x in copies)
        first,last=intervals[0][0],intervals[-1][1]
        active=sum(y-x for x,y in intervals)
        overlap=union((max(u,k["s"]),min(v,k["e"])) for u,v in intervals for k in kernels if k["e"]>u and k["s"]<v)
        executions=sorted((e for e in events if e["kind"]=="execute" and rid in e["rids"] and e["end"]>=sub["start"]),key=lambda e:e["start"])
        attention=None
        if executions:
            ex=executions[0];issued={x["corr"] for x in apis if ex["start"]<=x["s"]<=ex["end"]}
            hits=[k for k in kernels if k["corr"] in issued and any(v in k["name"].lower() for v in ("flashattn","flash_fwd","flashfwd","fmha","flash_attention"))]
            if hits:attention=min(hits,key=lambda k:k["s"])
        result.append(dict(run=folder.parent.relative_to(a.raw).as_posix(),job=job,rid=rid,byte_match=volume==expected,expected=expected,
            matched_bytes=volume,software_fragments=sum(sub["sizes"].values()),correlated_copy_calls=len(linked),copy_activities=len(copies),
            hardware_descriptors="unknown",first_h2d=first,last_h2d=last,api_return=max(x["e"] for x in linked),
            copy_intervals_ns=active,copy_gap_ns=last-first-active,compute_overlap_ns=sum(y-x for x,y in overlap),
            attention_ns=attention["s"] if attention else None,attention_symbol=attention["name"] if attention else None,
            clock_halfwidth_ns=(int(best["hi"])-int(best["lo"]))/2))
if result:
    with (root/"tables/live_cupti.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
print(len(result),"jobs with observed correlated H2D")
