"""Request-owned restore stages and byte-matched CUPTI copy/compute union. The first batch attention is an upper endpoint."""
from collections import defaultdict,Counter
import csv
from trace_analysis import raw,jsonl,get,save,rid,clip,measure,pct
def run():
    stages=[];gpu=[];meta=[];shortcuts=[];origins=[];slices=[];batches=[];separations=[]
    for folder in raw.glob("v2-*"):
        if not (folder/".verified").exists() or not (folder/"config.json").exists():continue
        cfg=get(folder/"config.json")
        for file in folder.glob("imports-*.jsonl"):
            for row in jsonl(file):
                origins.append(dict(run=folder.name,mode=cfg["mode"],rep=cfg["rep"],observer=int(cfg["observe"]),**row))
        configs=[p for p in folder.rglob("joins.jsonl")
                 if (p.parent/"before.json").is_file() and (p.parent/"after.json").is_file()]
        if not configs:continue
        arms=[w for p in configs for w in jsonl(p)]
        labels={r["id"]:(w,r) for w in arms for r in w["donors"]+w["peers"]}
        notices=defaultdict(dict)
        for event in jsonl(folder/"readiness.jsonl"):
            key=(event["job"],event["rid"])
            if event["kind"] in notices[key]:raise ValueError("duplicate notification event")
            notices[key][event["kind"]]=event["t"]
        for (job,owner),timestamps in notices.items():
            applied=timestamps.get("early_applied")
            if applied and (folder/"done.json").exists():
                assert "native_request_ack" in timestamps and "native_job_ack" in timestamps
            r=rid(owner)
            if r in labels and "worker_signal" in timestamps:
                w,_=labels[r]
                shortcuts.append(dict(run=folder.name,rep=cfg["rep"],observer=int(cfg["observe"]),job=job,rid=r,
                    arm=w["arm"],B=w["B"],applied=applied is not None,
                    worker_to_early_ms=(applied-timestamps["worker_signal"])/1e6 if applied else None,
                    early_to_native_ms=(timestamps["native_request_ack"]-applied)/1e6 if applied and "native_request_ack" in timestamps else None))
        events=[]
        for p in folder.glob("engine-*.jsonl"):events.extend(jsonl(p))
        physical=defaultdict(list);first_batch={}
        for e in sorted((e for e in events if e["kind"]=="model_batch"),key=lambda e:e["t"]):
            members={rid(r) for r in e["rids"]}
            tags={labels[r][0]["tag"] for r in members if r in labels}
            for tag in tags:physical[tag].append((e,members))
            for r in members.intersection(labels):first_batch.setdefault(r,(e["t"],members))
        run_key=dict(run=folder.name,mode=cfg["mode"],rep=cfg["rep"],gpu=cfg["gpu"],cpu=cfg["cpu"],observer=int(cfg["observe"]))
        for w in arms:
            group=physical[w["tag"]]
            if not group:continue
            donors={r["id"] for r in w["donors"]};peers={r["id"] for r in w["peers"]}
            coverage=set.union(*(ids for e,ids in group))
            batches.append(dict(**run_key,B=w["B"],L=w["L"],S=w["S"],background=w["background"],arm=w["arm"],
                batches=len(group),mixed=sum(bool(m & donors and m & peers) for e,m in group),
                donors_only=sum(bool(m) and m<=donors for e,m in group),peers_only=sum(bool(m) and m<=peers for e,m in group),
                expected=len(donors|peers),seen=len(coverage & (donors|peers)),extra=len(coverage-(donors|peers)),
                live_tokens=sum(e["real_tokens"] for e,m in group),padded_tokens=sum(e["padded_tokens"] for e,m in group)))
        for d in jsonl(folder/"split-ready.jsonl"):
            target={rid(r) for r in d["ready"]};sent={rid(r) for r in d["issued"]}
            if not target.intersection(labels):continue
            observed=[first_batch[r] for r in sent if r in first_batch]
            separations.append(dict(**run_key,step=d["step"],t=d["t"],ready=len(target),delayed=len(d["delayed"]),
                sent=len(sent),unexpected=len(sent-target),worker_seen=len(observed),
                worker_isolated=(len(observed)==len(sent) and all(t>=d["t"] and members<=target for t,members in observed) if observed else None)))
        if not events:continue
        events.sort(key=lambda e:e["t"])
        by=defaultdict(list);sched=defaultdict(list);exe=defaultdict(list);jobs=defaultdict(list);meta_c=Counter()
        for e in events:
            if e["kind"]=="sm_meta":meta_c[e["bytes"]]+=1
            if e.get("rid"):by[rid(e["rid"])].append(e)
            if e["kind"]=="batch":
                for r in e["tokens"]:sched[rid(r)].append(e)
            if e["kind"]=="execute":
                for r in e["rids"]:exe[rid(r)].append(e)
            if "job" in e:jobs[e["job"]].append(e)
        for n,v in meta_c.items():meta.append(dict(run=folder.name,mode=cfg["mode"],size=n,calls=v))
        captures=[]
        for path in folder.glob("cupti-[0-9]*/activities.csv"):
            with (path.parent/"anchors.csv").open() as f:anchors=list(csv.DictReader(f))
            if not anchors:continue
            anchor=min(anchors,key=lambda a:int(a["hi"])-int(a["lo"]))
            offset=(int(anchor["hi"])+int(anchor["lo"]))//2-int(anchor["cupti"])
            with path.open() as f:acts=list(csv.DictReader(f))
            for a in acts:a["s"]=int(a["start"])+offset;a["e"]=int(a["end"])+offset
            captures.append(acts)
        for jid,ee in jobs.items():
            own=next((e for e in ee if e["kind"]=="load_job"),None)
            if not own:continue
            r=rid(own["rid"])
            if r not in labels:continue
            for segment in (e for e in ee if e["kind"]=="pr_slice"):
                assert 0<=segment["offset"]<segment["offset"]+segment["entries"]<=segment["total_entries"]
                slices.append(dict(run=folder.name,mode=cfg["mode"],rep=cfg["rep"],rid=r,job=jid,
                    B=labels[r][0]["B"],**{x:segment[x] for x in ("t","offset","entries","total_entries","other_pending","prior_inflight_entries")}))
            w,q=labels[r];submit=[e for e in ee if e["kind"]=="submit" and e["h2d"]]
            if not submit:continue
            start=min(e["start"] for e in submit);end=max(e["end"] for e in submit);expected=sum(int(n)*v for e in submit for n,v in e["sizes"].items())
            def stamp(kind):return next((e["t"] for e in by[r] if e["kind"]==kind and e["t"]>=start),None)
            worker=stamp("worker_notice");notice=stamp("scheduler_notice");poll=next((e for e in ee if e["kind"]=="event_polled"),{})
            early=next((e for e in ee if e["kind"]=="early_ready"),{})
            # A synchronous load is already scheduled before its transfer is instantiated in the worker.
            admission=next((e for e in sched[r] if e["end"]>=(notice or q["arr"])),{})
            execute=next((e for e in exe[r] if e["end"]>=admission.get("start",start)),{})
            st=dict(run=folder.name,mode=cfg["mode"],B=w["B"],bg=w["background"],arm=w["arm"],rep=cfg["rep"],rid=r,job=jid,
                    bytes=expected,poll_bytes=poll.get("byte_count"),sync=own["sync"],returned=w["returned"],arr=q["arr"],start=start,end=end,
                    poll=poll.get("t"),worker=worker,notice=notice,admission=admission.get("end"),execute_start=execute.get("start"),
                    first=q["pub"][0][1],early_lo=early.get("lo"),early_hi=early.get("hi"),device_ms=1000*poll["device_s"] if poll.get("device_s") is not None else None)
            stages.append(st)
            for acts in captures:
                api=[a for a in acts if a["kind"] in ("runtime","driver") and "memcpy" in a["name"].lower() and any(e["start"]<=a["s"]<=e["end"] for e in submit)]
                ids={a["corr"] for a in api}
                copies=[(a["s"],a["e"],int(a["bytes"])) for a in acts if a["kind"]=="copy" and a["name"]=="1" and a["corr"] in ids]
                if not copies:continue
                total=sum(n for _,_,n in copies);regions=[(a,b) for a,b,n in copies];last=max(b for a,b in regions)
                kernels=[a for a in acts if a["kind"]=="kernel"]
                exec_api={a["corr"] for a in acts if a["kind"] in ("runtime","driver") and execute.get("start",0)<=a["s"]<=execute.get("end",0)}
                attention=next((a["s"] for a in sorted(kernels,key=lambda a:a["s"]) if a["s"]>=last and a["corr"] in exec_api and any(n in a["name"].lower() for n in ("flash","fmha","attention"))),None)
                duration=measure(regions);overlap=measure(clip(regions,[(a["s"],a["e"]) for a in kernels]))
                gpu.append(dict(**st,matched=total==expected,cupti_bytes=total,activities=len(copies),first_h2d=min(a for a,b in regions),last_h2d=last,attention=attention,
                               copy_union_ms=duration/1e6,overlap_pct=100*overlap/duration if duration else None,
                               dma_to_notice_ms=(notice-last)/1e6 if notice else None,dma_to_attention_ms=(attention-last)/1e6 if attention else None))
    save("controlled_stages.csv.gz",stages);save("controlled_cupti.csv",gpu);save("metadata_calls.csv",meta);save("notification_pairs.csv",shortcuts)
    save("runtime_modules.csv",origins);save("software_slices.csv.gz",slices)
    save("join_model_batches.csv",batches);save("split_ready_steps.csv",separations)
    print("observed admission chains / CUPTI jobs",len(stages),len(gpu))
if __name__=="__main__":run()
