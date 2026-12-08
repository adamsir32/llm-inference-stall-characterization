"""Normalize live client, scheduler and transfer records, retaining timing units and levels."""
import argparse
import csv
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

parser=argparse.ArgumentParser()
parser.add_argument("--raw",type=Path,default=Path("raw"))
parser.add_argument("--out",type=Path,default=Path("tables"))
args=parser.parse_args(); out=args.out;out.mkdir(exist_ok=True,parents=True)
tables=defaultdict(list)
def load(p):
    if not p.exists():return []
    with p.open(encoding="utf8") as f:return [json.loads(l) for l in f if l.strip()]
def save(name,rows):
    keys=dict.fromkeys(k for r in rows for k in r)
    with gzip.open(out/(name+".csv.gz"),"wt",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def union(intervals):
    if not intervals:return 0
    order=sorted(intervals);a,b=order[0];total=0
    for start,end in order[1:]:
        if start>b:total+=b-a;a,b=start,end
        else:b=max(b,end)
    return total+b-a
for config in args.raw.glob("*/*/config.json"):
    run=config.parent;cfg=json.loads(config.read_text());tag=run.relative_to(args.raw).as_posix()
    engine=sorted((e for p in run.glob("engine-*.jsonl") for e in load(p)),key=lambda e:e["t"])
    http={r["rid"]:r for r in load(run/"requests.jsonl") if "completions" in r["path"]}
    maps=defaultdict(list); stages=defaultdict(list); byjob=defaultdict(list)
    for e in engine:
        if "rid" in e and e["rid"]:stages[e["rid"]].append(e)
        if "job" in e:byjob[e["job"]].append(e)
        if e["kind"]=="batch":
            for rid,n in e["tokens"].items():maps[rid].append((e["end"],n))
        if e["kind"]=="batch_composition":
            tables["physical_batches"].append(dict(run=tag,t=e["t"],prefill_json=json.dumps(e["prefill"]),
                decode_json=json.dumps(e["decode"]),prefill_tokens=sum(e["prefill"].values()),
                decode_tokens=sum(e["decode"].values()),requests=len(set(e["prefill"])|set(e["decode"]))))
        if e["kind"] in ("cpu_pool","batch"):
            kind=e["kind"];used=e["used"] if kind=="cpu_pool" else e["capacity"]-e["free"]-1
            tables["pool"].append(dict(run=tag,t=e["t"],pool=kind,used=used,capacity=e["capacity"],
                                       evictable=e.get("evictable"),unit="CPU chunks" if kind=="cpu_pool" else "GPU blocks"))
        if e["kind"]=="submit":
            tables["fragments"].extend(dict(run=tag,job=e["job"],start=e["start"],end=e["end"],thread_ns=e["thread_ns"],
                                            h2d=e["h2d"],size=int(b),entries=n,backend=e.get("operation")) for b,n in e["sizes"].items())
    for job,events in byjob.items():
        def first(kind):return next((e for e in events if e["kind"]==kind),{})
        submit,transfer,polled,assigned=map(first,["submit","transfer","event_polled","load_job"])
        if not transfer:continue
        rid=assigned.get("rid");rsteps=maps.get(rid,[])
        admission=next((t for t,n in rsteps if t>=assigned.get("t",0)),None)
        marker=next((e["t"] for e in stages.get(rid,[]) if e["kind"]=="scheduler_notice"),None)
        tables["jobs"].append(dict(run=tag,job=job,rid=rid,h2d=transfer["h2d"],entries=sum(submit.get("sizes",{}).values()),
                  bytes=sum(int(b)*n for b,n in submit.get("sizes",{}).items()),cpu_chunks=transfer["cpu_chunks"],
                  gpu_blocks=transfer["gpu_blocks"],prep_ns=sum(e["end"]-e["start"] for e in events if e["kind"]=="list"),
                  prep_thread_ns=sum(e["thread_ns"] for e in events if e["kind"]=="list"),submit_start=submit.get("start"),
                  submit_end=submit.get("end"),submit_thread_ns=submit.get("thread_ns"),event_ms=1000*polled["device_s"] if polled.get("device_s") is not None else None,
                  poll_t=polled.get("t"),worker_notice=next((e["t"] for e in stages.get(rid,[]) if e["kind"]=="worker_notice"),None),
                  scheduler_notice=marker,following_admission=admission,sync=assigned.get("sync"),ok=polled.get("ok")))
    for wave in run.glob("wave-*"):
        if not (wave/"release").exists():continue
        sessions={}; details=[]
        for f in wave.rglob("events.jsonl"):
            es=load(f)
            sess=next((e for e in es if e["kind"]=="session"),None)
            if not sess:continue
            sid=sess["session_id"]
            tools=[e for e in es if e["kind"]=="tool"]
            calls=[e for e in es if e["kind"]=="llm" and e.get("request_id")]
            # Link to HTTP arrival even for multiple overlapping branches.
            served=[(e,http[e["request_id"]]) for e in calls if e["request_id"] in http]
            returns=defaultdict(list)
            for tool in tools:
                candidates=[(e,r) for e,r in served if r["start"]>=tool["end_ns"]]
                if candidates:
                    e,r=min(candidates,key=lambda v:v[1]["start"]);returns[e["request_id"]].append(tool)
            waiting=[];coverage=0;hits=0
            for e,r in served:
                rid=e["request_id"];ext=r.get("server_id") or rid
                ids=[k for k in set(stages)|set(maps) if rid in k or ext==k]
                has_lookup=False;load_jobs=[];local_hits=[];external=[]
                for key in ids:
                    evs=stages[key]
                    has_lookup |= any(i["kind"] in ("gpu_hit","lookup") for i in evs)
                    current_jobs=[i for i in evs if i["kind"]=="load_job"]
                    load_jobs.extend(current_jobs)
                    local_hits.extend(i["tokens"] for i in evs if i["kind"]=="gpu_hit")
                    external.extend(i["external_tokens"] for i in evs if i["kind"]=="lookup" and i["external_tokens"] is not None)
                    for item in current_jobs:
                        if item.get("sync"):continue
                        admitted=next((t for t,n in maps[key] if t>=item["t"]),None)
                        if admitted:waiting.append((item["t"],admitted))
                ret=bool(returns[rid]);known=bool(ids) and has_lookup
                coverage+=int(ret and known);hits+=int(ret and bool(load_jobs))
                chunks=r.get("chunks",[]);out_tokens=(r.get("usage") or {}).get("completion_tokens")
                gaps=[(b[0]-a[0])/1e6 for a,b in zip(chunks,chunks[1:])]
                itls=[(b[0]-a[0])/1e6 for a,b in zip(chunks,chunks[1:]) if a[1]==1 and b[1]==1]
                tables["live_requests"].append(dict(run=tag,wave=wave.name,sid=sid,rid=rid,agent=sess["agent"],start=r["start"],end=r["end"],
                    branch=e.get("branch_id"),temporal_return=ret,
                    engine_arrival=min((x["t"] for key in ids for x in stages[key] if x["kind"]=="engine_arrival"),default=None),
                    same_branch_return=(any(x.get("branch_id")==e["branch_id"] for x in returns[rid]) if e.get("branch_id") and ret else None),
                    tool_end=max((x["end_ns"] for x in returns[rid]),default=None),
                    engine_ids="|".join(ids),source_observed=known,prompt_tokens=max((x["prompt"] for key in ids for x in stages[key] if x["kind"]=="gpu_hit"),default=None),local_tokens=max(local_hits,default=None),external_tokens=max(external,default=None),
                    restore_jobs=len(load_jobs) if known or load_jobs else None,ttft_ms=(chunks[0][0]-r["start"])/1e6 if chunks else None,
                    first_content_only=bool(chunks),chunks=len(chunks),median_content_gap_ms=median(gaps) if gaps else None,
                    exact_itl_samples=len(itls),median_exact_itl_ms=median(itls) if itls else None,
                    output_tokens=out_tokens,prompt_sha=r["prompt_sha"],output_sha=r["output_sha"]))
            sessions[sid]=(sess,calls,tools,waiting)
            tables["live_sessions"].append(dict(run=tag,wave=wave.name,sid=sid,slot=f.relative_to(wave).parts[0],agent=sess["agent"],start=sess["start_ns"],end=sess["end_ns"],
                    tct_ms=(sess["end_ns"]-sess["start_ns"])/1e6,tool_events=len(tools),http_requests=len(served),temporal_returns=sum(bool(v) for v in returns.values()),
                    observed_returns=coverage,returns_with_load=hits,async_worker_to_admit_union_ms=union(waiting)/1e6,success=sess.get("success")))
            for ev in [sess,*calls,*tools]:
                tables["timeline"].append(dict(run=tag,wave=wave.name,sid=sid,kind=ev["kind"],start=ev["start_ns"],end=ev["end_ns"]))
            for a,b in waiting:tables["timeline"].append(dict(run=tag,wave=wave.name,sid=sid,kind="async_restore",start=a,end=b))
        # Counts may overlap for a branching Agent. Keep each state separate.
        sweep=defaultdict(Counter)
        for sid,(s,c,t,w) in sessions.items():
            periods={"llm":[(v["start_ns"],v["end_ns"]) for v in c],"tool":[(v["start_ns"],v["end_ns"]) for v in t],"kv":w}
            for kind,pairs in periods.items():
                for a,b in pairs:sweep[a][sid,kind]+=1;sweep[b][sid,kind]-=1
        active=Counter()
        for tick,delta in sorted(sweep.items()):
            active.update(delta)
            counts=Counter(k for (sid,k),v in active.items() if v>0)
            tables["concurrency"].append(dict(run=tag,wave=wave.name,t=tick,llm=counts["llm"],tool=counts["tool"],kv=counts["kv"]))
    for r in load(run/"controlled.jsonl"):
        before=r["before"];after=r["after"];k="vllm:kv_offload_load_bytes_total"
        peers=r["peers"];loads=r["donors"];start=min(p["arr"] for p in peers);end=max(p["end"] for p in peers+loads)
        itls=[(b[1]-a[1])/1e6 for p in peers for a,b in zip(p["pub"],p["pub"][1:]) if b[0]-a[0]==1]
        tables["waves"].append(dict(run=tag,case=r["key"],B=r["B"],config=json.dumps(r["config"]),background=r.get("background","decode"),arm=r["arm"],rep=r["rep"],
                    expected=r["expected"],measured_bytes=after[k]-before[k] if k in after and k in before else None,
                    wave_ms=(end-start)/1e6,peer_last_ms=(max(p["end"] for p in peers)-start)/1e6,
                    median_peer_itl_ms=median(itls) if itls else None,max_peer_itl_ms=max(itls,default=None),
                    donor_ttft_ms=median((p["pub"][0][1]-p["arr"])/1e6 for p in loads) if loads else None,
                    throughput=sum(len(p["tokens"]) for p in peers+loads)*1e9/(end-start),
                    peer_hashes="|".join(p["sha"] for p in peers),donor_hashes="|".join(p["sha"] for p in loads)))
paired=defaultdict(dict)
for r in tables["waves"]:paired[r["run"],r["B"],r["config"],r["rep"],r["background"]][r["arm"]]=r
for (run,B,config,rep,background),arms in paired.items():
    if not {"resident","restore"}.issubset(arms):continue
    baseline,restored=arms["resident"],arms["restore"]
    delta={k:restored[k]-baseline[k] for k in ("wave_ms","peer_last_ms","median_peer_itl_ms","max_peer_itl_ms","donor_ttft_ms","throughput") if restored[k] is not None and baseline[k] is not None}
    tables["paired"].append(dict(run=run,B=B,config=config,rep=rep,background=background,
        restored_bytes=restored["measured_bytes"],resident_bytes=baseline["measured_bytes"],expected=restored["expected"],
        exact_restore=restored["measured_bytes"]==restored["expected"] and baseline["measured_bytes"]==0,
        matched_increment=(restored["measured_bytes"] is not None and baseline["measured_bytes"] is not None and
                           restored["measured_bytes"]-baseline["measured_bytes"]==restored["expected"]),
        donor_output_match=restored["donor_hashes"]==baseline["donor_hashes"],
        peer_output_match=restored["peer_hashes"]==baseline["peer_hashes"],**delta))
for name,rows in tables.items():
    if rows:save(name,rows)
print({k:len(v) for k,v in tables.items()})
