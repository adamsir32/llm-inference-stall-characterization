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
    d2h=[x for x in acts if x["kind"]=="copy" and x["name"]=="2"]
    waves=[json.loads(line) for line in (folder.parent/"controlled.jsonl").read_text().splitlines()] if (folder.parent/"controlled.jsonl").exists() else []
    normjobs={}
    table=root/"tables/jobs.csv.gz"
    if table.exists():
        with gzip.open(table,"rt",encoding="utf8") as f:normjobs={(x["run"],x["job"]):x for x in csv.DictReader(f)}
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
            hits=[k for k in kernels if k["corr"] in issued and k["s"]>=last and any(v in k["name"].lower() for v in ("flashattn","flash_fwd","flashfwd","fmha","flash_attention","flashinfer","flash::"))]
            if hits:attention=min(hits,key=lambda k:k["s"])
        tag=folder.parent.relative_to(a.raw).as_posix()
        j=normjobs.get((tag,str(job)),{})
        wave,donor=next(((w,d) for w in waves for d in w["donors"] if d["id"] in rid),({},{}))
        overlap_d2h=union((max(u,k["s"]),min(v,k["e"])) for u,v in intervals for k in d2h if k["e"]>u and k["s"]<v)
        within=[x for x in apis if sub["start"]<=x["s"]<=sub["end"]]
        result.append(dict(run=tag,trace_source="Nsight Systems" if "nsys" in tag else "standalone CUPTI",job=job,rid=rid,byte_match=volume==expected,expected=expected,
            matched_bytes=volume,software_fragments=sum(sub["sizes"].values()),correlated_copy_calls=len(linked),copy_activities=len(copies),
            hardware_descriptors="unknown",tool_return_ns=wave.get("tool_return"),request_arrival_ns=donor.get("arr"),
            thread_prep_ns=j.get("prep_thread_ns"),thread_submit_ns=j.get("submit_thread_ns"),submit_wall_ns=sub["end"]-sub["start"],
            poll_ns=j.get("poll_t"),worker_notice_ns=j.get("worker_notice"),scheduler_notice_ns=j.get("scheduler_notice"),
            batch_ns=j.get("following_admission"),first_token_ns=donor["pub"][0][1] if donor.get("pub") else None,
            all_apis_in_submit=len(within),copy_api_names="|".join(sorted({x["name"] for x in linked})),
            first_h2d=first,last_h2d=last,api_return=max(x["e"] for x in linked),
            concurrent_d2h_ns=sum(y-x for x,y in overlap_d2h),d2h_activities_in_trace=len(d2h),
            copy_intervals_ns=active,copy_gap_ns=last-first-active,compute_overlap_ns=sum(y-x for x,y in overlap),
            attention_ns=attention["s"] if attention else None,attention_symbol=attention["name"] if attention else None,
            clock_halfwidth_ns=(int(best["hi"])-int(best["lo"]))/2))
if result:
    with (root/"tables/live_cupti.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
print(len(result),"jobs with observed correlated H2D")
