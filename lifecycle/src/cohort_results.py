"""Separate session distributions from across-service uncertainty, and retain output mismatches."""
import csv
import gzip
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean,median,stdev
root=Path(__file__).resolve().parents[1];tables=root/"tables"
def read(name):
    with gzip.open(tables/(name+".csv.gz"),"rt",encoding="utf8") as f:return list(csv.DictReader(f))
def write(name,rows):
    if rows:
        with (tables/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def q(vals,p):
    if not vals:return None
    vals=sorted(vals);i=p*(len(vals)-1);j=int(i);return vals[j]+(vals[min(j+1,len(vals)-1)]-vals[j])*(i-j)
def bounds(v):
    if len(v)!=3:return None,None
    h=4.30265273*stdev(v)/(3**.5);return mean(v)-h,mean(v)+h
def grouped(rows,keys):
    d=defaultdict(list)
    for r in rows:d[tuple(r.get(k) for k in keys)].append(r)
    return d
sess=read("live_sessions");req=read("live_requests");per=grouped(req,["run","wave","sid"])
items=[]
for s in sess:
    m=re.fullmatch(r"(.*)-r(\d+)-obs(\d)",s["run"].split("/")[0])
    if not m:continue
    rr=per[s["run"],s["wave"],s["sid"]]
    ttfts=[float(r["ttft_ms"]) for r in rr if r["ttft_ms"]]
    last=int(s["end"]);start=int(s["start"]);ws=float(s["async_worker_to_admit_union_ms"])
    items.append(dict(setting=m[1],rep=m[2],observe=m[3],wave=s["wave"],agent=s["agent"],slot=s["slot"],
                 tct_ms=float(s["tct_ms"]),request_count=len(rr),stream_ttft_ms=median(ttfts) if ttfts else None,
                 tool_events=int(s["tool_events"]),temporal_returns=int(s["temporal_returns"]),
                 returns_loaded=int(s["returns_with_load"]),source_known=int(s["observed_returns"]),
                 success=s["success"]=="True",wait_ms=ws,wait_pct=ws*1e8/(last-start)))
co=[]
for key,v in grouped(items,["setting","observe","wave","agent"]).items():
    procs=grouped(v,["rep"]);times=[r["tct_ms"] for r in v];means=[median([r["tct_ms"] for r in z]) for z in procs.values()]
    lo,hi=bounds(means)
    tt=[r["stream_ttft_ms"] for r in v if r["stream_ttft_ms"] is not None]
    co.append(dict(zip(("setting","observe","wave","agent"),key),sessions=len(v),processes=len(procs),success=sum(r["success"] for r in v),
        p50_tct_ms=q(times,.5),p95_tct_ms=q(times,.95),p99_tct_ms=q(times,.99),mean_service_median_ms=mean(means),
        service_median_ci95lo=lo,service_median_ci95hi=hi,streaming_sessions=len(tt),median_session_stream_ttft_ms=q(tt,.5),
        request_count=sum(r["request_count"] for r in v),observed_returns=sum(r["source_known"] for r in v),
        restored_returns=sum(r["returns_loaded"] for r in v),max_single_session_kv_wait_pct=max(r["wait_pct"] for r in v)))
write("workflow_distributions",co)
waves=[]
for (cfg,wave),v in grouped([r for r in items if r["observe"]=="1" and r["setting"].startswith("native-")],["setting","wave"]).items():
    rates=[]
    for _,z in grouped(v,["rep"]).items():
        known=sum(x["source_known"] for x in z)
        if known:rates.append(100*sum(x["returns_loaded"] for x in z)/known)
    if rates:
        lo,hi=bounds(rates)
        waves.append(dict(setting=cfg,wave=wave,processes=len(rates),per_process_percent="|".join(f"{p:.6f}" for p in rates),
                     mean_percent=mean(rates),approx95_low=lo,approx95_high=hi,observed_returns=sum(x["source_known"] for x in v),
                     actual_restores=sum(x["returns_loaded"] for x in v)))
write("recovery_rate_by_restart",waves)
print(len(co),"workflow distribution rows")
