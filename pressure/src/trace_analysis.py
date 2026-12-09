"""Analyses use same-host monotonic timestamps. Missing counters and unobserved stages remain empty."""
import bisect
from collections import Counter,defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics as st

root=Path(__file__).resolve().parents[1];raw=root/"raw/unpacked";tables=root/"tables";tables.mkdir(exist_ok=True)
DENSE_LAYER_PARAMS=32*(2*4096**2+2*4096*1024+3*4096*14336)
def jsonl(p):
    if p.exists():
        with p.open(encoding="utf8") as f:
            for line in f:yield json.loads(line)
def get(p):return json.loads(p.read_text(encoding="utf8"))

@lru_cache(maxsize=1)
def wave_inventory(directory):
    """Select one complete copy per service protocol and wave without consulting performance."""
    trials=defaultdict(list)
    for folder in sorted(directory.glob("v2-*")):
        if not (folder/".verified").is_file() or not (folder/"config.json").is_file():continue
        identifier=get(folder/".condition.json")
        config=json.dumps(get(folder/"config.json"),sort_keys=True,separators=(",",":"))
        config_sha=hashlib.sha256(config.encode()).hexdigest()
        for wave in sorted(folder.glob("wave-*")):
            before=(wave/"before.json").is_file()
            after=(wave/"after.json").is_file()
            trials[identifier["label"],config_sha,wave.name].append(dict(series=identifier["label"],config_sha=config_sha,run=folder.name,
                wave=wave.name,start_ns=int(identifier["stamp"]),process_done=(folder/"done.json").is_file(),
                before=before,after=after))
    selected=set();inventory=[]
    for rows in trials.values():
        closed=[row for row in rows if row["before"] and row["after"]]
        best=min(closed,key=lambda row:(not row["process_done"],row["start_ns"])) if closed else None
        for row in rows:
            row["selected"]=row is best
            row["selected_run"]=best["run"] if best else ""
            if row is best:selected.add(directory/row["run"]/row["wave"])
            inventory.append(row)
    return selected,inventory
def pct(values,q):
    v=sorted(x for x in values if x is not None)
    if not v:return None
    t=(len(v)-1)*q;i=int(t);return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(t-i)
def union(spans):
    result=[]
    for a,b in sorted((a,b) for a,b in spans if a is not None and b is not None and b>a):
        if result and a<=result[-1][1]:result[-1]=(result[-1][0],max(b,result[-1][1]))
        else:result.append((a,b))
    return result
def measure(spans):return sum(b-a for a,b in union(spans))
def clip(A,B):
    a=union(A);b=union(B);i=j=0;out=[]
    while i<len(a) and j<len(b):
        lo=max(a[i][0],b[j][0]);hi=min(a[i][1],b[j][1])
        if hi>lo:out.append((lo,hi))
        if a[i][1]<=b[j][1]:i+=1
        else:j+=1
    return out
def save(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    op=gzip.open if name.endswith(".gz") else open
    with op(tables/name,"wt",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def rid(v):
    name=re.sub(r"-[0-9a-f]{8}$","",re.sub(r"^(?:chatcmpl-|cmpl-)","",v))
    # The completions endpoint appends the prompt index before its engine UUID.
    return re.sub(r"-\d+$","",name) if v.startswith("cmpl-") else name
def metric(d,key):
    vals=[v for k,v in d.items() if k.split("{")[0]=="vllm:"+key]
    return sum(vals) if vals else None
def delta(a,b,key):
    x=metric(a,key);y=metric(b,key)
    if y is None:return None
    return y-(x if x is not None else 0)
def uspan(p):
    spans=list(jsonl(p));sess=next((e for e in spans if e["kind"]=="session"),None)
    names={e["event_id"]:e["name"] for e in spans if e.get("event_id")}
    origins={e["request_id"]:(e.get("branch_id"),names.get(e.get("parent_id"))) for e in spans if e["kind"]=="llm" and e.get("request_id")}
    return sess,[(e["start_ns"],e["end_ns"]) for e in spans if e["kind"]=="tool" and e.get("end_ns")],origins

def isolated_bandwidths():
    # Highest repeat-median sustained rate across available isolated sizes for each direction.
    groups=defaultdict(list)
    for f in raw.glob("arbitration-*/data.csv"):
        if not ((f.parent/".verified").exists() and (f.parent/"done.json").exists()):continue
        if not re.fullmatch(r"arbitration-r\d+",get(f.parent/".condition.json")["label"]):continue
        with f.open(encoding="utf8") as fp:
            lines=iter(fp)
            header=next((line for line in lines if line.startswith("rep,case_id,sample,")),None)
            if header is None:continue
            for r in csv.DictReader(lines,fieldnames=header.strip().split(",")):
                if r.get("verified")!="1" or r["short_bytes"]!="0" or r["dir"] not in ("0","1"):continue
                ms=float(r["long_end_ms"])-float(r["long_begin_ms"])
                if ms>0:groups[r["dir"],r["rep"],r["long_bytes"]].append(int(r["long_bytes"])/ms/1e6)
    return tuple(max((st.median(v) for (direction,rep,n),v in groups.items() if direction==d),default=52.) for d in ("0","1"))

def lease_occupancy(records,t0,t1):
    held=0;peak=0;page_ns=0;active_ns=0;previous=t0;initial=0
    for event in records:
        timestamp=event["t"]
        if timestamp>=t1:break
        delta=event["pages"] if event["policy"]=="ttl_grant" else -event["pages"]
        if timestamp>=t0:
            duration=timestamp-previous
            page_ns+=duration*held
            if held:active_ns+=duration
            peak=max(peak,held);previous=timestamp
        held+=delta
        if held<0:raise ValueError("TTL return without a recorded grant")
        if timestamp<t0:initial=held
    duration=t1-previous
    page_ns+=duration*held
    if held:active_ns+=duration
    return dict(ttl_start_pages=initial,ttl_end_pages=held,ttl_peak_pages=max(peak,held),
                ttl_page_seconds=page_ns/1e9,ttl_active_seconds=active_ns/1e9)

_bandwidths=None
def analyze(folder):
    global _bandwidths
    if _bandwidths is None:_bandwidths=isolated_bandwidths()
    cfg=get(folder/"config.json");agentwaves=[];sessionrows=[];requestrows=[];jobrows=[];timelines=[];pressrows=[];oracles=[];frags=[];revisits=[];pools=[]
    if all(n in (-2,-3) for b,n,g,w in cfg["waves"]):return [[],[],[],[],[],[],[],[],[],[]]
    base=dict(run=folder.name,rep=cfg["rep"],mode=cfg["mode"],gpu=cfg["gpu"],cpu=cfg["cpu"],observer=int(cfg["observe"]))
    runtime=get(folder/"runtime.json") if (folder/"runtime.json").exists() else {}
    base["effective_gpu_GiB"]=runtime["kv_tokens"]/8192 if runtime.get("kv_tokens") else (cfg["gpu"] if cfg["mode"]!="auto" else None)
    reqs=list(jsonl(folder/"requests.jsonl"))
    events=[]
    for p in folder.glob("engine-*.jsonl"):events.extend(jsonl(p))
    events.sort(key=lambda e:e["t"])
    lease_events=[e for e in events if e["kind"]=="policy" and e.get("policy") in ("ttl_grant","ttl_reclaim")]
    byrid=defaultdict(list);jobs=defaultdict(list);owners={};batches=defaultdict(list);pressure=[]
    for e in events:
        k=e["kind"]
        if "rid" in e:byrid[rid(e["rid"])].append(e)
        if "job" in e:jobs[e["job"]].append(e)
        if k in ("load_job","store_job") and e.get("rid"):owners[e["job"]]=rid(e["rid"])
        if k=="batch":
            for r in e["tokens"]:batches[rid(r)].append(e["end"])
        if k=="pressure":pressure.append(e)
    jr=[]
    for jid,ee in jobs.items():
        submits=[e for e in ee if e["kind"]=="submit"];trans=next((e for e in ee if e["kind"]=="transfer"),None)
        if not trans:continue
        total=sum(int(n)*count for e in submits for n,count in e["sizes"].items())
        polled=next((e for e in ee if e["kind"]=="event_polled"),{})
        r=owners.get(jid,"");rr=byrid[r]
        start=min((e["start"] for e in submits),default=trans["start"])
        notice=next((e["t"] for e in rr if e["kind"]=="scheduler_notice" and e["t"]>=start),None)
        worker=next((e["t"] for e in rr if e["kind"]=="worker_notice" and e["t"]>=start),None)
        admission=next((t for t in batches[r] if t>=(notice or start)),None)
        probe=next((e for e in ee if e["kind"]=="early_ready"),{})
        row=dict(job=jid,rid=r,h2d=int(trans["h2d"]),start=start,submitted=max((e["end"] for e in submits),default=None),polled=polled.get("t"),
                 worker=worker,notice=notice,admission=admission,bytes=total,polled_bytes=polled.get("byte_count"),device_ms=(polled["device_s"]*1000 if polled.get("device_s") is not None else None),
                 fragments=sum(sum(e["sizes"].values()) for e in submits),submit_thread_us=sum(e["thread_ns"] for e in submits)/1000,
                 submit_wall_us=sum(e["end"]-e["start"] for e in submits)/1000,list_thread_us=sum(e["thread_ns"] for e in ee if e["kind"]=="list")/1000,
                 list_wall_us=sum(e["end"]-e["start"] for e in ee if e["kind"]=="list")/1000,transfer_thread_us=trans["thread_ns"]/1000,
                 early_lo=probe.get("lo"),early_hi=probe.get("hi"),sync=next((e["sync"] for e in ee if e["kind"]=="load_job"),None))
        jr.append(row)
        for e in submits:
            for n,count in e["sizes"].items():frags.append(dict(**base,job=jid,bytes_per_entry=n,entries=count,h2d=row["h2d"]))
    service_loads=defaultdict(list)
    for job in jr:
        if job["h2d"]:service_loads[job["rid"]].append(job)
    selected,_=wave_inventory(raw)
    for wave in sorted(folder.glob("wave-*")):
        if wave not in selected:continue
        match=re.fullmatch(r"wave-(\d+)-(-?\d+)-(\d+)-(\d+)",wave.name)
        B,N,gap,wait=map(int,match.groups());key={**base,"B":B,"N":N,"gap":gap,"wait":wait}
        if N in (-2,-3):continue
        track_timeline=(cfg["mode"]=="native" and cfg["observe"] and cfg["gpu"]==48 and cfg["cpu"]==24
                        and (cfg["rep"],B,N) in {(0,32,32768),(2,64,16384),(2,128,8192),(3,128,-4)})
        sessions={};calls=[];tools={};source_tasks=[];origins={}
        if N in (-1,-4):
            for p in wave.glob("source-*.json"):
                z=get(p);name=z["session"];sessions[name]=(z["start"],z["end"],z.get("exact",False))
                source_tasks.append(z)
                tools[name]=[(t["start"],t["end"]) for t in z["tools"]]
                for q in z["requests"]:
                    calls.append(dict(session=name,rid=q["rid"],start=q["arr"],end=q["end"],chunks=q["chunks"],usage=q["usage"],output_sha=q["output_sha"],prompt_sha=q["input_sha"],status=200))
        else:
            for dest in wave.iterdir():
                if not dest.is_dir():continue
                p=next((p for p in dest.rglob("events.jsonl") if "repo" not in p.parts),None)
                if not p:continue
                e,t,requests=uspan(p)
                origins.update(requests)
                if e:sessions[dest.name]=(e["start_ns"],e["end_ns"],e.get("success"))
                tools[dest.name]=t
            for q in reqs:
                name=q.get("session")
                if name in sessions and sessions[name][0]<=q["start"]<=sessions[name][1] and q.get("path","").endswith("completions"):calls.append(q)
        if not sessions:continue
        t0=min(r[0] for r in sessions.values());t1=max(r[1] for r in sessions.values())
        work=[j for j in jr if t0<=j["start"]<t1]
        real_rids={q["rid"] for q in calls};by_job=defaultdict(list)
        for j in work:
            if j["h2d"]:by_job[j["rid"]].append(j)
        good=[j for j in work if j["h2d"] and j["rid"] in real_rids]
        d2h=[j for j in work if not j["h2d"]]
        pressure_w=[e for e in pressure if t0<=e["t"]<t1]
        running=[e["running"] for e in pressure_w];phys=[e["physical"] for e in pressure_w]
        max_pages=max((sum(e["remote"].values()) for e in pressure_w),default=None)
        occupied_ns=sum(sum(e["remote"].values())*(f["t"]-e["t"]) for e,f in zip(pressure_w,pressure_w[1:]))
        allocated={}
        for engine_rid in {r for e in pressure_w for r in e["remote"]}:
            allocated[engine_rid]=[(e["t"],e["n"]) for e in byrid[rid(engine_rid)] if e["kind"]=="alloc_physical"]
        checkouts=any(e["kind"]=="alloc_physical" for e in events)
        def new_pages(event):
            pages=0
            for r,count in event["remote"].items():
                alloc=allocated[r];i=bisect.bisect_right(alloc,(event["t"],float("inf")))-1
                if i>=0:pages+=min(count,alloc[i][1])
            return pages
        page_samples=[new_pages(e) for e in pressure_w]
        new_ns=sum(n*(f["t"]-e["t"]) for n,e,f in zip(page_samples,pressure_w,pressure_w[1:]))
        for e,new in zip(pressure_w,page_samples):
            if e["remote"] or e["preempted"] or (N==32768 and cfg["rep"]==0 and cfg["mode"]=="native"):
                pressrows.append(dict(**key,t=e["t"],running=e["running"],queued_main=e["queued"],waiting_all=sum(v for k,v in e.get("states",{}).items() if k.startswith("WAITING")) if "states" in e else None,physical=e["physical"],remote=len(e["remote"]),referenced_pages=sum(e["remote"].values()),new_pages=new if checkouts else None,free=e["free"],preempt=len(e["preempted"])))
        recover=[];waiting=[];transfers=[];flags=set()
        for j in work:
            if j["polled"]:transfers.append((j["start"],j["polled"]))
            if j in good and j["admission"]:waiting.append((j["start"],j["admission"]))
            jobrows.append(dict(**key,**j))
        session_records=[];candidate_ids=set();real_requests=[]
        for name,(a,b,ok) in sessions.items():
            sequence=sorted((q for q in calls if q["session"]==name),key=lambda q:q["start"])
            own_ids_session={q["rid"] for q in sequence}
            peer_ids=real_rids-own_ids_session
            peer_bounds=union((j["start"],j["polled"]) for j in work if j["rid"] in peer_ids and j["polled"])
            starts=[q["start"] for q in sequence]
            for _,end in tools[name]:
                idx=bisect.bisect_left(starts,end)
                if idx<len(sequence):candidate_ids.add(sequence[idx]["rid"])
            covered=0;own=[];bodytimes=[]
            seen_inputs={}
            for q in sequence:
                r=q["rid"];events_r=byrid[r];lookup=[e for e in events_r if e["kind"]=="lookup" and e.get("external_tokens") is not None]
                gpu=[e for e in events_r if e["kind"]=="gpu_hit"]
                # Only the first completed lookup on initial admission contributes to token accounting.
                source=lookup[0] if lookup else None
                prm=(q.get("usage") or {}).get("prompt_tokens") or next((e["prompt"] for e in events_r if e["kind"]=="engine_arrival"),None)
                local=source["local_tokens"] if source else (gpu[0]["tokens"] if gpu else None)
                ext=source["external_tokens"] if source else (0 if gpu and cfg["mode"] in ("gpu","gpumatched") else None)
                fresh=max(0,prm-local-ext) if None not in (prm,local,ext) else None
                pubs=q.get("chunks",[]);ttft=(pubs[0][0]-q["start"])/1e6 if pubs else None
                itl=[(j[0]-i[0])/1e6 for i,j in zip(pubs,pubs[1:]) if j[1]==1]
                own_j=by_job[r];own+= [(j["start"],j["admission"]) for j in own_j if j["admission"]]
                peer_exposure=measure(clip([(q["start"],q["end"])],peer_bounds)) if events else None
                previous=seen_inputs.get(q.get("prompt_sha"))
                record=dict(**key,session=name,rid=r,arr=q["start"],end=q["end"],status=q.get("status"),prompt=prm,local=local,external=ext,fresh=fresh,
                            final_usage=int(q.get("status")==200 and (q.get("usage") or {}).get("completion_tokens") is not None),
                            earlier_same_input=int(previous is not None) if q.get("prompt_sha") else None,
                            prior_same_rid=previous["rid"] if previous else None,
                            prior_same_usage=previous["final_usage"] if previous else None,
                            prior_same_gap_ms=(q["start"]-previous["end"])/1e6 if previous else None,
                            prior_same_output=int(q.get("output_sha")==previous["output_sha"]) if previous else None,
                            workflow_branch=origins.get(r,(None,None))[0],workflow_parent=origins.get(r,(None,None))[1],
                            relay_prep_ms=(q["start"]-q["ingress"])/1e6 if "ingress" in q else None,
                            peer_transfer_envelope_ms=peer_exposure/1e6 if peer_exposure is not None else None,
                            loaded=sum(j["bytes"] for j in own_j),jobs=len(own_j),ttft=ttft,itl_p95=pct(itl,.95),itl_samples=len(itl),
                            output_sha=q.get("output_sha"),input_sha=q.get("prompt_sha"),candidate=int(r in candidate_ids),return_observed=int(bool(lookup or gpu)))
                real_requests.append(record);requestrows.append(record);bodytimes.append((q["start"],q["end"]))
                if q.get("prompt_sha"):seen_inputs[q["prompt_sha"]]=record
                if track_timeline:
                    timelines.append(dict(**key,session=name,kind="model",start=q["start"]-t0,end=q["end"]-t0))
            exposed=measure(clip(bodytimes,transfers+waiting))
            own_ns=measure(clip(bodytimes,own))
            s=dict(**key,session=name,TCT_ms=(b-a)/1e6,success=ok,requests=len(sequence),tool_ms=measure(tools[name])/1e6,
                   own_restore_union_ms=own_ns/1e6,transfer_window_upper_ms=exposed/1e6)
            sessionrows.append(s);session_records.append(s)
            if track_timeline:
                for kind,sp in (("session",[(a,b)]),("tool",tools[name]),("restore",own)):
                    timelines.extend(dict(**key,session=name,kind=kind,start=x-t0,end=y-t0) for x,y in sp)
        session_of={q["rid"]:q["session"] for q in calls}
        for e in events:
            if e["kind"]!="revisit" or not t0<=e["t"]<t1:continue
            reader=rid(e["rid"]);sources=e.get("async_allocator_sources")
            direct=sum(n for _,n in sources) if sources is not None else None
            cross=None
            if sources is not None and reader in session_of:
                cross=sum(n for owner,n in sources if rid(owner) in session_of and session_of[rid(owner)]!=session_of[reader])
            evidence=dict(**key,rid=reader,t=e["t"],tested=e["checked"],matched=e["matched"],
                          eviction_owner_known=sum(row[3] for row in e["source"] if row[0]),
                          evicted_after_async_lookup=sum(row[3] for row in e["source"] if row[1]),
                          evicted_with_remote=sum(row[3] for row in e["source"] if row[2]),
                          async_alloc_evictions=direct,other_session_async_alloc_evictions=cross)
            loads=service_loads[reader]
            lookups=sum(v["kind"]=="revisit" for v in byrid[reader])
            bytes_expected=e["checked"]*2**21
            if (reader in session_of and len(loads)==lookups==1 and e["remote_tokens"]==e["checked"]*16
                    and loads[0]["bytes"]==loads[0]["polled_bytes"]==bytes_expected and loads[0]["polled"] is not None
                    and e["t"]<=loads[0]["start"]<=loads[0]["polled"]<=t1):
                evidence.update(confirmed_job=loads[0]["job"],confirmed_h2d_bytes=bytes_expected)
            revisits.append(evidence)
        starts=sorted(j["start"] for j in good)
        gaps=[(b-a)/1e6 for a,b in zip(starts,starts[1:])]
        before=get(wave/"before.json");after=get(wave/"after.json")
        h=delta(before,after,"kv_offload_load_bytes_total");d=delta(before,after,"kv_offload_store_bytes_total")
        active_span=(t1-t0)/1e9
        own_h=sum(j["bytes"] for j in good);tt=[r["ttft"] for r in real_requests if r["ttft"] is not None]
        queried=[r for r in real_requests if r["fresh"] is not None];den=sum(r["prompt"] for r in queried)
        own_ids={j["rid"] for j in good}
        batch_e=[e for e in events if e["kind"]=="batch" and t0<=e["t"]<t1]
        model_e=[e for e in events if e["kind"]=="model_batch" and t0<=e["t"]<t1]
        pool_state={};last_bin=None
        for e in events:
            if e["t"]>t1:break
            if e["kind"]=="batch":
                pool_state["gpu_referenced_GiB"]=(e["capacity"]-e["free"])/512
            elif e["kind"]=="cpu_pool" and e["capacity"]:
                unit=cfg["cpu"]/e["capacity"]
                pool_state.update(cpu_occupied_GiB=e["used"]*unit,cpu_evictable_GiB=e["evictable"]*unit)
            else:continue
            if e["t"]>=t0 and (e["t"]-t0)//100_000_000!=last_bin:
                last_bin=(e["t"]-t0)//100_000_000
                pools.append(dict(**key,seconds=(e["t"]-t0)/1e9,**pool_state))
        gate_events=[e for e in events if e["kind"]=="policy" and e.get("policy") in ("new_bytes","referenced_bytes") and t0<=e["t"]<t1]
        leases=[e for e in lease_events if t0<=e["t"]<t1]
        lease_state={}
        if cfg["mode"] in ("ttl","ttlhigh") and cfg["observe"] and model_e:
            lease_state=lease_occupancy(lease_events,t0,t1)
            lease_state["ttl_reclaimed_pages"]=sum(e["pages"] for e in leases if e["policy"]=="ttl_reclaim")
            lease_state["ttl_deferred_granted_pages"]=sum(e["pages"] for e in leases if e["policy"]=="ttl_grant" and e.get("path")=="deferred")
        row=dict(**key,**lease_state,sessions=len(sessions),calls=len(calls),valid_calls=sum(q.get("status")==200 for q in calls),wall_s=active_span,
                 final_usage_calls=sum(q["final_usage"] for q in real_requests),
                 ttl_granted_pages=sum(e["pages"] for e in leases if e["policy"]=="ttl_grant") if lease_state else None,
                 ttl_forced_reclaim_pages=sum(e["pages"] for e in leases if e["policy"]=="ttl_reclaim" and e.get("forced")) if lease_state else None,
                 byte_gate_checks=len(gate_events) if gate_events else None,
                 byte_gate_deferrals=sum(not e["allowed"] for e in gate_events) if gate_events else None,
                 source_wrapped=sum(q["wrapped_exact"] for q in source_tasks) if source_tasks and all("wrapped_exact" in q for q in source_tasks) else None,
                 source_first_correct=sum(q["first_line_correct"] for q in source_tasks) if source_tasks and all("first_line_correct" in q for q in source_tasks) else None,
                 source_explicit_choice=sum(q["explicit_tool_choice"] is not None for q in source_tasks) if source_tasks and all("explicit_tool_choice" in q for q in source_tasks) else None,
                 source_contains=sum(q.get("contains",False) for q in source_tasks) if source_tasks else None,
                 passed=sum(r[2] is True for r in sessions.values()),tct_p50_ms=pct([r["TCT_ms"] for r in session_records],.5),
                 tct_p95_ms=pct([r["TCT_ms"] for r in session_records],.95),ttft_n=len(tt),ttft_p95_ms=pct(tt,.95),actual_prompt_p50=pct([r["prompt"] for r in real_requests],.5),
                 itl_requests=sum(q["itl_samples"]>0 for q in real_requests),itl_samples=sum(q["itl_samples"] for q in real_requests),
                 itl_request_p95_median_ms=pct([q["itl_p95"] for q in real_requests],.5),
                 load_GiB=h/2**30 if h is not None else None,store_GiB=d/2**30 if d is not None else None,load_counter_before=metric(before,"kv_offload_load_bytes_total") is not None,
                 external_query_tokens=delta(before,after,"external_prefix_cache_queries_total"),external_hit_tokens=delta(before,after,"external_prefix_cache_hits_total"),
                 preemptions=delta(before,after,"num_preemptions_total"),own_jobs=len(good) if events else None,own_GiB=own_h/2**30 if events else None,
                 peer_envelope_requests=sum((q["peer_transfer_envelope_ms"] or 0)>0 for q in real_requests) if events else None,
                 h2d_owner_coverage=len(good)/sum(j["h2d"] for j in work) if sum(j["h2d"] for j in work) else None,
                 d2h_owner_coverage=sum(j["rid"] in real_rids for j in d2h)/len(d2h) if d2h else None,
                 unconsumed_or_replaced_GiB=max(0,d/2**30-(h or 0)/2**30-cfg["cpu"]) if d is not None and (h is not None or events) else None,
                 matched_requests=len(own_ids) if events else None,observed_candidates=sum(r["candidate"] and r["return_observed"] for r in real_requests),
                 restored_candidates=len(candidate_ids & own_ids) if events else None,tool_candidates=len(candidate_ids),burst_pairs5ms=sum(x<=5 for x in gaps),gap_pairs=len(gaps),
                 max_remote_requests=max((len(e["remote"]) for e in pressure_w),default=None),max_remote_GiB=max_pages/512 if max_pages is not None else None,
                 referenced_GiB_s=occupied_ns/512/1e9 if pressure_w else None,new_GiB_s=new_ns/512/1e9 if pressure_w and checkouts else None,
                 max_new_GiB=max(page_samples)/512 if page_samples and checkouts else None,engine_peak=max(running,default=None),batch_peak=max(phys,default=None),queued_main_peak=max((e["queued"] for e in pressure_w),default=None),
                 model_batches=len(model_e) if model_e else None,model_live_peak=max((e["real_reqs"] for e in model_e),default=None),
                 model_padded_peak=max((e["padded_reqs"] for e in model_e),default=None),model_tokens_peak=max((e["padded_tokens"] for e in model_e),default=None),
                 mixed_batches=sum(e["prefill_reqs"]>0 and e["decode_reqs"]>0 for e in model_e) if model_e else None,
                 peak_evictions=max((e["evicted"] for e in batch_e),default=None),evictions=sum(e["evicted"] for e in batch_e) if batch_e else None,
                 source_requests=len(queried),gpu_token_hit=sum(r["local"] for r in queried)/den if den else None,cpu_token_hit=sum(r["external"] for r in queried)/den if den else None,
                 fresh_token_fraction=sum(r["fresh"] for r in queried)/den if den else None,output_tok_s=(delta(before,after,"generation_tokens_total") or 0)/active_span,
                 goodput60=sum(r["success"] is True and r["TCT_ms"]<=60000 for r in session_records)/active_span,
                 goodput180=sum(r["success"] is True and r["TCT_ms"]<=180000 for r in session_records)/active_span)
        agentwaves.append(row)
        if events:
            # Entire submission-to-observation windows include intervening compute. This is a deliberately broad exposure bound.
            exposure=measure(clip([(t0,t1)],transfers+waiting))/1e9
            long_tool=max((measure(clip(tools[s],[(t0,t1)]))/1e9 for s in sessions),default=0)
            # Fixed real-model path. Give the device generous service ceilings. Ignore attention,
            # LM head and decoding FLOPs, and allow 256 MiB of weights to survive every batch.
            params=DENSE_LAYER_PARAMS
            fresh=sum(q["fresh"] for q in queried if q["status"]==200)
            done_rids={q["rid"] for q in real_requests if q["status"]==200}
            forwards=sum(1 for e in events if e["kind"]=="execute" and t0<=e["start"]<=e["end"]<=t1 and
                         e["rids"] and all(rid(identity) in done_rids for identity in e["rids"]))
            compute_floor=fresh*2*params/8e14
            weight_floor=max(0,forwards-1)*(2*params-256*2**20)/2.1e12
            lb1=max(active_span-exposure,long_tool,compute_floor,weight_floor,0)
            eligible=[j for j in work if j["polled"] and t0<=j["start"]<=j["polled"]<=t1]
            h_b=sum(j["bytes"] for j in eligible if j["h2d"]);d_b=sum(j["bytes"] for j in eligible if not j["h2d"])
            bh,bd=_bandwidths
            lower2=max(lb1,h_b/(bh*1e9),d_b/(bd*1e9))
            oracles.append(dict(**key,wall_s=active_span,exposure_s=exposure,tool_span_lower_s=long_tool,
                        O1_saving_s=max(0,active_span-lb1),O2_saving_s=max(0,active_span-lower2),h2d_inside=h_b,d2h_inside=d_b,
                        model_forwards=forwards,prompt_matmul_floor_s=compute_floor,weight_read_floor_s=weight_floor,oracle2_h_GBs=bh,oracle2_d_GBs=bd,
                        own_exposure_sum_s=sum(r["own_restore_union_ms"] for r in session_records)/1000,session_sum_s=sum(r["TCT_ms"] for r in session_records)/1000))
    return [agentwaves,sessionrows,requestrows,jobrows,timelines,pressrows,oracles,frags,revisits,pools]

if __name__=="__main__":
    groups=[[] for _ in range(10)]
    _,inventory=wave_inventory(raw)
    save("wave_attempts.csv",inventory)
    for folder in sorted(raw.glob("v2-*")):
        if not (folder/".verified").exists():continue
        if not ((folder/"done.json").exists() or (folder/"failure.json").exists()):continue
        values=analyze(folder)
        for group,rows in zip(groups,values):group.extend(rows)
    for name,rows in zip(("waves.csv","sessions.csv.gz","requests.csv.gz","transfers.csv.gz","timeline.csv.gz","pressure.csv.gz","oracles.csv","fragments.csv.gz","revisits.csv.gz","pools.csv.gz"),groups):save(name,rows)
    print("waves, sessions, requests, jobs",*[len(x) for x in groups[:4]])
