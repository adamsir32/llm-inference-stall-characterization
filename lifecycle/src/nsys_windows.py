"""Extract synchronized NVTX windows, actual GPU activities and available device-wide samples."""
import argparse
from bisect import bisect_left
import csv
import gzip
import sqlite3
from pathlib import Path
from statistics import median

p=argparse.ArgumentParser();p.add_argument("sqlite",type=Path);p.add_argument("out",type=Path)
a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
db=sqlite3.connect(a.sqlite.resolve().as_uri()+"?mode=ro",uri=True)
db.row_factory=sqlite3.Row
names={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
def cols(t):return {r["name"] for r in db.execute("pragma table_info("+t+")")}
def union(intervals):
    out=[]
    for l,h in sorted(intervals):
        if h<=l:continue
        if out and l<=out[-1][1]:out[-1]=(out[-1][0],max(h,out[-1][1]))
        else:out.append((l,h))
    return out
def elapsed(z):return sum(h-l for l,h in z)
def save(name,rows):
    if not rows:return
    opener=gzip.open if name.endswith(".gz") else open
    with opener(a.out/name,"wt",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
strings=dict(db.execute("select id,value from StringIds"))
windows=[]
for r in db.execute("select start,end,text,textId from NVTX_EVENTS where end is not null"):
    title=r["text"] or strings.get(r["textId"],"")
    if title.startswith(("kv-op/","kv-dma/")):windows.append((r["start"],r["end"],title))
if not windows:raise ValueError("No matching NVTX ranges")
events=[];summary=[];samples=[]
# Store hardware samples only while relevant compute and copy activities really overlap.
# For an isolated arm use its own GPU intervals.
metrics="GPU_METRICS" in names and {"timestamp","metricId","value"}<=cols("GPU_METRICS")
metric_names={}
if metrics and "TARGET_INFO_GPU_METRICS" in names:
    for r in db.execute("select * from TARGET_INFO_GPU_METRICS"):
        key=(r["typeId"],r["metricId"]);metric_names[key]=r["metricName"] if "metricName" in r.keys() else str(key)
measurements=list(db.execute("select timestamp,typeId,metricId,value from GPU_METRICS order by timestamp")) if metrics else []
times=[r[0] for r in measurements]
for l,h,title in sorted(windows):
    co=[];sm=[];ops=[];copybytes=0;kstarts=[];kends=[]
    for table in ("CUPTI_ACTIVITY_KIND_KERNEL","CUPTI_ACTIVITY_KIND_MEMCPY"):
        if table not in names:continue
        for r in db.execute("select * from "+table+" where start>=? and start<? and end<=? order by start",(l,h,h)):
            s,e=r["start"],r["end"];size=0
            if table.endswith("MEMCPY"):
                kind="memcpy";sym=str(r["copyKind"]);size=r["bytes"];co.append((s,e));copybytes+=size
            else:
                sym=str(strings.get(r["shortName"],""))
                if "sleep" in sym.lower():kind="gate"
                elif any(n in sym for n in ["copy_words","scatter"]):kind="sm_copy";sm.append((s,e))
                else:kind="model";ops.append((s,e));kstarts.append(s);kends.append(e)
            events.append(dict(range=title,start=s,end=e,kind=kind,symbol=sym,bytes=size,stream=r["streamId"],corr=r["correlationId"]))
    cu=union(co);su=union(sm);ou=union(ops);xfer=union(co+sm)
    both=union((max(l1,l2),min(h1,h2)) for l1,h1 in ou for l2,h2 in xfer)
    span=cu[-1][1]-cu[0][0] if cu else 0
    gaps=[max(0,s-e) for s,e in zip(kstarts[1:],kends[:-1])]
    launch_times=[]
    for name in ("CUPTI_ACTIVITY_KIND_RUNTIME","CUPTI_ACTIVITY_KIND_DRIVER"):
        if name not in names:continue
        for r in db.execute("select start,nameId from "+name+" where start>=? and start<? order by start",(l,h)):
            symbol=str(strings.get(r["nameId"],"")).lower()
            if "launch" in symbol and ("kernel" in symbol or "graph" in symbol):launch_times.append(r["start"])
    launch_times.sort()
    api_gaps=[b-a for a,b in zip(launch_times,launch_times[1:])]
    summary.append(dict(range=title,window_ns=h-l,memcpy_records=len(co),memcpy_bytes=copybytes,memcpy_union_ns=elapsed(cu),
              memcpy_envelope_ns=span,memcpy_gaps_ns=span-elapsed(cu),copy_window_fraction=elapsed(cu)/(h-l),
              sm_copy_union_ns=elapsed(su),model_kernels=len(ops),model_union_ns=elapsed(ou),model_xfer_overlap_ns=elapsed(both),
              kernel_idle_gap_median_ns=median(gaps) if gaps else None,kernel_idle_gap_max_ns=max(gaps,default=None),
              kernel_or_graph_launch_api_records=len(launch_times),api_start_gap_median_ns=median(api_gaps) if api_gaps else None))
    fields=title.split("/")
    paired_window=fields[0]=="kv-op" and fields[2]!="alone" and fields[-1]=="0"
    selected=both if paired_window else union(ou+xfer)
    if metrics:
        for start,end in selected:
            for t,typ,metric,val in measurements[bisect_left(times,start):bisect_left(times,end)]:
                samples.append(dict(range=title,t=t,metric=metric_names.get((typ,metric),str(metric)),value=val))
save("nsys_windows.csv",summary);save("nsys_activity.csv.gz",events);save("nsys_samples.csv.gz",samples)
print(len(windows),"ranges",len(events),"activities",len(samples),"hardware observations")
