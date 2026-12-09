"""Summarize arbitration, operator-side copies, frontend interference, and process-level matched controls."""
from collections import defaultdict
import csv
import gzip
import json
import re
from pathlib import Path
import statistics as st
from comparisons import interval
from trace_analysis import raw,tables,jsonl,get,pct,save,union,measure,clip,delta,wave_inventory

def request_metrics(q):
    times=q["pub"]
    gaps=[(b[1]-a[1])/1e6 for a,b in zip(times,times[1:]) if b[0]==a[0]+1]
    return dict(ttft=(times[0][1]-q["arr"])/1e6,tct=(q["end"]-q["arr"])/1e6,itl95=pct(gaps,.95),itl50=pct(gaps,.5),itl_n=len(gaps))

def backend_contrasts(samples):
    """A process is one replicate. Use the same side kernel in both dependency arms."""
    cells=defaultdict(list)
    for r in samples:
        cells[r["run"],r["access_order"],r["dependency"],r["fragment"]].append(r)
    pairs=[]
    for run,order,dependency,size in sorted(cells):
        if size!=2**16:continue
        fine=cells[run,order,dependency,size]
        coarse=cells[run,order,dependency,2**21]
        rec=dict(run=run,order=order,dependency=dependency)
        for metric in ("thread_ms","wall_ms","copy_after_ms"):
            rec[metric]=st.median(x[metric] for x in fine)-st.median(x[metric] for x in coarse)
        pairs.append(rec)
    # Interaction in each process, followed by an interval over independent processes.
    for r in pairs.copy():
        if r["dependency"]!="dependent":continue
        independent=next(x for x in pairs if x["run"]==r["run"] and x["order"]==r["order"] and x["dependency"]=="independent")
        pairs.append(dict(run=r["run"],order=r["order"],dependency="dependent_minus_independent",
                     **{k:r[k]-independent[k] for k in ("thread_ms","wall_ms","copy_after_ms")}))
    output=[]
    for order,condition in sorted({(r["order"],r["dependency"]) for r in pairs}):
        group=[r for r in pairs if r["order"]==order and r["dependency"]==condition]
        summary=dict(access_order=order,condition=condition,processes=len(group))
        for metric in ("thread_ms","wall_ms","copy_after_ms"):
            deltas=[r[metric] for r in group]
            summary[metric]=st.mean(deltas)
            summary[metric+"_low"],summary[metric+"_high"]=interval(deltas)
        output.append(summary)
    return output

def summarize():
    arb=[];layer=[];host=[];fg=[];pairs=[];join=[];io_rows=[];cupti=[];samples=[];pareto=[];nsys=[];three_way=[]
    backend=[]
    selected,_=wave_inventory(raw)
    for folder in raw.iterdir():
        if not (folder/".verified").exists() or not (folder/"done.json").exists():continue
        label=get(folder/".condition.json")["label"]
        if label.startswith("backend-r"):
            rows=list(jsonl(folder/"backend.jsonl"))
            settings={(r["fragment"],r["access_order"],r["dependency"],r["trial"]) for r in rows}
            expected={(f,o,d,i) for f in (2**16,2**21) for o in ("ANY","STREAM")
                      for d in ("ready","independent","dependent") for i in range(3)}
            assert settings==expected and len(rows)==36 and len({r["source_sha256"] for r in rows})==1
            for r in rows:
                assert r["verified"] and r["entries"]*r["fragment"]==r["bytes"]==971*2**21
                assert r["dependency"]!="dependent" or r["copy_before_ms"]+0.02>=r["gate_end_ms"]
                backend.append(dict(run=folder.name,gate_ms=r["gate_end_ms"]-r["gate_start_ms"],**r))
        data=folder/"data.csv"
        if data.exists():
            lines=data.read_text(encoding="utf8",errors="replace").splitlines()
            try:i=next(i for i,line in enumerate(lines) if line.startswith("rep,case_id,sample,long_bytes"))
            except StopIteration:i=None
            if i is not None:
                for v in csv.DictReader(lines[i:]):
                    if not str(v["rep"]).isdigit():continue
                    x={k:float(val) for k,val in v.items() if val is not None}
                    for k in ("long_bytes","short_bytes","frag","group","depth","mode","split","dir","phase","rep","verified","sample","case_id"):x[k]=int(x[k])
                    if not x["verified"]:raise ValueError("invalid transfer "+str(folder))
                    x["long_ms"]=x["long_end_ms"]-x["long_begin_ms"]
                    x["bw"]=x["long_bytes"]/x["long_ms"]/1e6 if x["long_ms"] and x["long_bytes"] else None
                    x["short_latency_us"]=1000*x["short_end_ms"]-x["short_call_us"]
                    x["short_stream_wait_us"]=1000*x["short_begin_ms"]-x["short_call_us"]
                    x["wakeup_us"]=x["short_call_us"]-x["due_us"]
                    x["arrived_during"]=1000*x["long_begin_ms"]<=x["short_call_us"]<=1000*x["long_end_ms"]
                    x["stream_envelope_overlap_ms"]=max(0,min(x["long_end_ms"],x["short_end_ms"])-max(x["short_begin_ms"],x["long_begin_ms"]))
                    x["run"]=folder.name;x["series"]=re.sub(r"-r\d+$","",label)
                    arb.append(x)
        if (folder/"layers.jsonl").exists():
            for v in jsonl(folder/"layers.jsonl"):layer.append({k:w for k,w in v.items() if k!="groups"}|{"transfer_union_ms":measure(v["groups"]),"last_group_ready_ms":max((b for a,b in v["groups"]),default=None)})
        config=get(folder/"config.json") if (folder/"config.json").exists() else {}
        matched_rep=re.search(r"-r(\d+)$",label)
        rep=config.get("rep",int(matched_rep[1]) if matched_rep else None);mode=config.get("mode")
        foreground_files=[p for p in folder.rglob("foreground.jsonl") if p.parent in selected]
        foreground_groups={w["tag"].rsplit("-",1)[-1]:w for f in foreground_files for w in jsonl(f)}
        dma_windows=union((int(a["anchor_ns"]+1e6*a["long_begin_ms"]),int(a["anchor_ns"]+1e6*a["long_end_ms"])) for a in arb if a["run"]==folder.name)
        for p in folder.rglob("tools*.json"):
            group=p.stem.split("-")[-1]
            wave=foreground_groups.get(group)
            front_window=union((q["arr"],q["end"]) for q in wave["requests"]) if wave else []
            for worker in get(p):
                for z in worker:
                    interval=[(z["t0"],z["t1"])]
                    host.append(dict(run=folder.name,rep=rep,series=label.split("-r")[0] if not config else mode,
                        direction=wave["direction"] if wave else None,B=wave["B"] if wave else None,
                        group=group,tool=z["tool"],start=z["t0"],end=z["t1"],wall_ms=(z["t1"]-z["t0"])/1e6,
                        cpu_ms=z["thread_ns"]/1e6,bytes=z["bytes"],foreground_envelope_ms=measure(clip(interval,front_window))/1e6,
                        dma_event_envelope_ms=measure(clip(interval,dma_windows))/1e6))
        profile=folder/"timeline.csv.gz"
        bins=defaultdict(list)
        if profile.exists():
            with gzip.open(profile,"rt",newline="") as f:
                for rec in csv.DictReader(f):bins[rec["range"]].append(rec)
        for path in folder.glob("cupti-arb-*/activities.csv"):
            tag=path.parent.name.removeprefix("cupti-").replace("-","/")
            with path.open() as f:
                for rec in csv.DictReader(f):
                    if rec["kind"]=="copy":
                        bins[tag].append(dict(kind="copy",start=rec["start"],end=rec["end"],direction=rec["name"],bytes=rec["bytes"],stream=rec["stream"],corr=rec["corr"]))
                    elif rec["kind"] in ("driver","runtime"):
                        bins[tag].append(dict(kind="api",name=rec["name"],start=rec["start"],end=rec["end"],corr=rec["corr"]))
        if bins:
            trial={(a["case_id"],a["sample"]):a for a in arb if a["run"]==folder.name}
            for tag,events in bins.items():
                copies=[q for q in events if q["kind"]=="copy"]
                _,case,sample=tag.split("/");a=trial[int(case),int(sample)]
                h=sum(int(q["bytes"]) for q in copies if q["direction"]=="1")
                d=sum(int(q["bytes"]) for q in copies if q["direction"]=="2")
                expected_h=(a["long_bytes"] if a["dir"] in (0,2) else 0)+(a["short_bytes"] if a["dir"] in (0,3) else 0)
                expected=a["long_bytes"]+a["short_bytes"]
                matched=(h==expected_h and d==expected-expected_h)
                spans=union((int(q["start"]),int(q["end"])) for q in copies)
                gaps=[b0-a1 for (_,a1),(b0,_) in zip(spans,spans[1:])]
                api=[q for q in events if q["kind"]=="api" and "memcpy" in q["name"].lower()]
                streams=defaultdict(list);launches=defaultdict(list)
                for q in copies:streams[q["stream"]].append(q)
                for q in api:launches[q["corr"]].append((int(q["start"]),int(q["end"])))
                small=[vs[0] for vs in streams.values() if len(vs)==1 and int(vs[0]["bytes"])==a["short_bytes"]]
                detail={}
                if matched and len(small)==1:
                    q=small[0];s0,s1=int(q["start"]),int(q["end"])
                    detail["short_copy_us"]=(s1-s0)/1e3
                    calls=launches[q["corr"]]
                    if calls:
                        call=min(t[0] for t in calls);returned=max(t[1] for t in calls)
                        detail["short_api_to_device_us"]=(s0-call)/1e3
                        detail["short_api_end_to_device_us"]=(s0-returned)/1e3
                        other=[v for v in copies if v["stream"]!=q["stream"] and launches[v["corr"]]]
                        detail["bulk_bytes_with_api"]=sum(int(v["bytes"]) for v in other)
                        detail["already_submitted_unfinished_bytes"]=sum(int(v["bytes"]) for v in other if max(t[1] for t in launches[v["corr"]])<=call<int(v["end"]))
                        detail["later_submit_finished_before_short_bytes"]=sum(int(v["bytes"]) for v in other if min(t[0] for t in launches[v["corr"]])>=returned and int(v["end"])<=s0)
                envelope=spans[-1][1]-spans[0][0] if spans else 0
                nsys.append(dict(run=folder.name,tag=tag,series=label,mode=a["mode"],expected_bytes=expected,
                        expected_h=expected_h,h_bytes=h,d_bytes=d,byte_match=matched,api_events=len(api),memcpy_activities=len(copies),
                        bytes=sum(int(q["bytes"]) for q in copies),active_ms=measure(spans)/1e6,
                        envelope_ms=envelope/1e6,internal_gap_ms=sum(gaps)/1e6 if matched else None,
                        largest_gap_us=max(gaps,default=0)/1e3 if matched else None,
                        any_stream_activity_fraction=measure(spans)/envelope if envelope and matched else None,**detail))
        for p in foreground_files:
            waves=list(jsonl(p));per={(v["B"],v["tools"]):v for v in waves if v["direction"]=="none"}
            for w in waves:
                base=per[(w["B"],w["tools"])]
                for i,(q,a) in enumerate(zip(w["requests"],base["requests"])):
                    m=request_metrics(q);ref=request_metrics(a)
                    row=dict(run=folder.name,mode=mode,rep=rep,observer=int(config["observe"]),tag=w["tag"],direction=w["direction"],frag=w["frag"],depth=w["depth"],B=w["B"],tools=w["tools"],slot=i,
                             exact=q["sha"]==a["sha"],start=q["arr"],end=q["end"],**m)
                    fg.append(row)
                    pairs.append(row|{"dtct":m["tct"]-ref["tct"],"dttft":m["ttft"]-ref["ttft"],"ditl95":m["itl95"]-ref["itl95"] if None not in (m["itl95"],ref["itl95"]) else None})
        injected=defaultdict(list)
        for notice in jsonl(folder/"counterfact.jsonl"):injected[notice["tag"]].append(notice)
        for p in folder.rglob("joins.jsonl"):
            if p.parent not in selected:continue
            prime=p.parent/"counter-prime.json"
            protocol=("primed" if get(prime)["ok"] else "prime_unverified") if prime.is_file() else "original"
            for w in jsonl(p):
                h=delta(w["before"],w["after"],"kv_offload_load_bytes_total")
                d=delta(w["before"],w["after"],"kv_offload_store_bytes_total")
                submitted=[e for e in injected[w["tag"]] if e["kind"]=="submitted"]
                injected_bytes=sum(e["bytes"] for e in submitted)
                valid_bytes=sum(e["bytes"] for e in injected[w["tag"]] if e["kind"]=="verified" and e["ok"])
                last_peer=max(q["end"] for q in w["peers"])
                phase={}
                if mode=="counterfact":
                    planned=[w["L"]*131072,w["S"]*131072] if w["arm"] in ("pure_dma","resident_dma") else []
                    phase["injection_plan_match"]=[(e["index"],e["bytes"],e["due"]) for e in submitted]==[
                        (i,n,w["returned"]+i*4_000_000) for i,n in enumerate(planned)]
                    phase["first_submit_delay_ms"]=(submitted[0]["start"]-w["returned"])/1e6 if submitted else None
                for role in ("donors","peers"):
                    for i,q in enumerate(w[role]):
                        join.append(dict(run=folder.name,rep=rep,mode=mode,gpu=config["gpu"],cpu=config["cpu"],observer=int(config["observe"]),tag=w["tag"],arm=w["arm"],B=w["B"],L=w["L"],S=w["S"],
                                background=w["background"],role=role,id=i,sha=q["sha"],counter_protocol=protocol,expected=w.get("expected",(w["L"]+w["S"])*131072),h2d=h,d2h=d,returned=w["returned"],start=q["arr"],end=q["end"],
                                injected=injected_bytes,injected_verified=valid_bytes,injected_before_peer_end=sum(e["bytes"] for e in submitted if e["end"]<=last_peer),**phase,**request_metrics(q)))
        output=[]
        for p in folder.glob("io-*.jsonl"):output.extend(jsonl(p))
        for z in output:
            if z["kind"]=="byte_sample" and not z["ok"]:raise ValueError("background byte check")
        tagged=defaultdict(list)
        for z in output:tagged[z["tag"]].append(z)
        for tag,logs in tagged.items():
            for kind in ("output_copy","worker_output","injected","copy_event","byte_sample"):
                for field in set(e.get("field",e.get("d","all")) for e in logs if e["kind"]==kind):
                    rr=[e for e in logs if e["kind"]==kind and e.get("field",e.get("d","all"))==field]
                    times=[(e["end"]-e["start"])/1e3 for e in rr if "start" in e]
                    io_rows.append(dict(run=folder.name,rep=rep,observer=int(config["observe"]),tag=tag,kind=kind,field=field,n=len(rr),wall_p50_us=pct(times,.5),wall_p95_us=pct(times,.95),
                                        thread_p95_us=pct([e["thread_ns"]/1e3 for e in rr if "thread_ns" in e],.95),bytes=sum(e.get("bytes",0) for e in rr),device_event_ms=sum(e.get("ms",0) for e in rr)))
        for p in folder.glob("cupti-F-*/activities.csv"):
            tag=p.parent.name[6:]
            with (p.parent/"anchors.csv").open() as f:anchors=list(csv.DictReader(f))
            if not anchors:continue
            anchor=min(anchors,key=lambda r:int(r["hi"])-int(r["lo"]))
            offset=(int(anchor["hi"])+int(anchor["lo"]))//2-int(anchor["cupti"])
            with p.open() as f:ar=list(csv.DictReader(f))
            for e in ar:e["s"]=int(e["start"])+offset;e["e"]=int(e["end"])+offset
            copies=[e for e in ar if e["kind"]=="copy"];spans={}
            wave=foreground_groups.get(tag.rsplit("-",1)[-1])
            # iohooks closes this capture after issuing step 20 and synchronizing.
            fragment_bytes=wave["frag"]*2**20 if wave else None
            writes=[e for e in copies if e["name"]=="2" and int(e["bytes"])==fragment_bytes]
            expected_write=sum(z["bytes"] for z in tagged[tag] if z["kind"]=="injected" and z["d"]=="d2h" and z["step"]<=20)
            observed_write=sum(int(e["bytes"]) for e in writes)
            write_streams={e["stream"] for e in writes}
            write_match=(wave is not None and wave["tag"]==tag and expected_write==observed_write
                         and (expected_write>0)==(wave["direction"] in ("d2h","both"))
                         and len(write_streams)==int(expected_write>0))
            write_spans=union((e["s"],e["e"]) for e in writes)
            kernels=union((e["s"],e["e"]) for e in ar if e["kind"]=="kernel")
            if wave and wave["tools"] and ar:
                bulk=union((e["s"],e["e"]) for e in copies if int(e["bytes"])==wave["frag"]*2**20 and e["name"] in ("1","2") and wave["direction"]!="none")
                common=clip(bulk,kernels)
                capture=[(min(e["s"] for e in ar),max(e["e"] for e in ar))]
                for tool in host:
                    if tool["run"]!=folder.name or tool["group"]!=tag.rsplit("-",1)[-1]:continue
                    active=clip([(tool["start"],tool["end"])],capture)
                    if not active:continue
                    three_way.append(dict(run=folder.name,rep=rep,tag=tag,direction=wave["direction"],tool=tool["tool"],
                        start=tool["start"],end=tool["end"],wall_ms=tool["wall_ms"],cpu_ms=tool["cpu_ms"],
                        observed_ms=measure(active)/1e6,bulk_ms=measure(clip(active,bulk))/1e6,
                        kernel_ms=measure(clip(active,kernels))/1e6,three_way_ms=measure(clip(active,common))/1e6))
            for name,n in (("h","1"),("d","2")):spans[name]=[(e["s"],e["e"]) for e in copies if e["name"]==n]
            api=[e for e in ar if e["kind"] in ("driver","runtime") and "memcpy" in e["name"].lower()]
            critical=[]
            ready={z["copy_start"]:z for z in tagged[tag] if z["kind"]=="output_ready"}
            for z in tagged[tag]:
                if z["kind"]!="output_copy":continue
                a=[e for e in api if z["start"]<=e["s"]<=e["e"]<=z["end"]]
                ids={e["corr"] for e in a}
                linked=[e for e in copies if e["corr"] in ids and e["name"]=="2" and int(e["bytes"])==z["bytes"]]
                if len(linked)!=1:continue
                e=linked[0];launch=next(v for v in a if v["corr"]==e["corr"])
                critical.append((e["s"],e["e"]))
                wait=[(launch["e"],e["s"])]
                write_wait=clip(wait,write_spans)
                checked=write_match and e["stream"] not in write_streams
                marks=ready.get(z["start"],{}) if z["field"]=="sampled_token_ids" else {}
                samples.append(dict(run=folder.name,mode=mode,rep=rep,tag=tag,field=z["field"],bytes=z["bytes"],api_us=(launch["e"]-launch["s"])/1e3,
                              api_start_to_device_us=(e["s"]-launch["s"])/1e3,device_us=(e["e"]-e["s"])/1e3,
                              direction=wave["direction"] if wave else None,host_tools=wave["tools"] if wave else None,
                              correlation=e["corr"],stream=e["stream"],api_end_ns=int(launch["end"]),copy_start_ns=int(e["start"]),
                              writeback_expected_bytes=expected_write,writeback_activity_bytes=observed_write,
                              writeback_match=checked,after_return_wait_us=measure(wait)/1e3,
                              writeback_during_wait_us=measure(write_wait)/1e3 if checked else None,
                              kernels_during_wait_us=measure(clip(wait,kernels))/1e3,
                              writeback_with_kernel_during_wait_us=measure(clip(write_wait,kernels))/1e3 if checked else None,
                              **{k:marks.get(k) for k in ("main_to_before_us","before_to_after_us","main_to_after_us")},
                              anchor_uncert_us=(int(anchor["hi"])-int(anchor["lo"]))/1e3))
            cupti.append(dict(run=folder.name,mode=mode,rep=rep,tag=tag,copies=len(copies),h_ms=measure(spans["h"])/1e6,d_ms=measure(spans["d"])/1e6,
                        kernel_api_gap_p95_us=pct([(b-a)/1000 for a,b in zip(sorted(e["s"] for e in ar if "launchkernel" in e["name"].lower() and e["kind"]=="runtime"),sorted(e["s"] for e in ar if "launchkernel" in e["name"].lower() and e["kind"]=="runtime")[1:])],.95),
                        overlap_ms=measure(clip(spans["h"],spans["d"]))/1e6,h_bytes=sum(int(e["bytes"]) for e in copies if e["name"]=="1"),d_bytes=sum(int(e["bytes"]) for e in copies if e["name"]=="2"),matched_critical=len(critical)))
    base_short=defaultdict(list);base_long=defaultdict(list)
    def short_control(a):
        return a["run"],a["short_bytes"],int(a["dir"] in (1,2)),a["split"]
    def long_control(a):
        return (a["run"],a["long_bytes"],int(a["dir"] in (1,3)),a["mode"],
                a["frag"],a["group"],a["depth"],a["split"])
    for a in arb:
        if not a["long_bytes"]:base_short[short_control(a)].append(a["short_latency_us"])
        if not a["short_bytes"]:base_long[long_control(a)].append(a["long_ms"])
    for a in arb:
        s=base_short[short_control(a)];l=base_long[long_control(a)]
        a["short_amp"]=a["short_latency_us"]/st.median(s) if s and a["long_bytes"] else None
        a["long_amp"]=a["long_ms"]/st.median(l) if l and a["short_bytes"] else None
        a["short_control_samples"]=len(s);a["long_control_samples"]=len(l)
        if a["short_amp"] and a["long_amp"] and a["short_amp"]>0:
            u=1/a["short_amp"];v=1/a["long_amp"];a["jain_normalized"]=(u+v)**2/(2*(u*u+v*v))
    selected=[a for a in arb if a["series"]=="arbitration" and a["short_bytes"]==2*2**20 and a["long_bytes"]==2**30 and a["frag"]==65536 and a["phase"]==35 and a["dir"]==0 and a["arrived_during"]]
    bins=defaultdict(list)
    for a in selected:bins[a["mode"],a["group"],a["depth"]].append(a)
    for (m,g,d),r in bins.items():
        pareto.append(dict(mode=m,group=g,depth=d,n=len(r),procs=len({v["rep"] for v in r}),bw=pct([v["bw"] for v in r],.5),cpu_us=pct([v["producer_cpu_us"] for v in r],.5),short_p95_us=pct([v["short_latency_us"] for v in r],.95)))
    for p in pareto:
        p["front"]=not any(q["bw"]>=p["bw"] and q["cpu_us"]<=p["cpu_us"] and q["short_p95_us"]<=p["short_p95_us"]
                           and (q["bw"]>p["bw"] or q["cpu_us"]<p["cpu_us"] or q["short_p95_us"]<p["short_p95_us"]) for q in pareto)
    for name,rows in (("arb.csv.gz",arb),("pareto.csv",pareto),("layers.csv",layer),("host_tools.csv.gz",host),("foreground.csv.gz",pairs),("joins.csv.gz",join),("io.csv",io_rows),("cupti_overlap.csv",cupti),("critical_output.csv.gz",samples)):save(name,rows)
    save("nsys_ranges.csv",nsys)
    save("host_cupti.csv.gz",three_way)
    save("backend_dependency.csv",backend)
    save("backend_contrasts.csv",backend_contrasts(backend))
    print("arbitration, layers, foreground, joined, CUPTI",len(arb),len(layer),len(fg),len(join),len(samples))
if __name__=="__main__":summarize()
