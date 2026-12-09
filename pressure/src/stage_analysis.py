"""Request-owned restore stages and byte-matched CUPTI copy/compute union. The first batch attention is an upper endpoint."""
from collections import defaultdict,Counter
import csv
from trace_analysis import raw,jsonl,get,save,rid,clip,measure,delta,wave_inventory
from pending_wait import short_waits

def physical_sequence(arm,group,hits):
    slots={request["id"]:(role,i) for role in ("peers","donors") for i,request in enumerate(arm[role])}
    seen=set()
    geometry=[];membership=[];work=[]
    for event,_ in group:
        ids=[rid(r) for r in event["rids"]]
        seen.update(ids)
        geometry.append(tuple(event[k] for k in ("real_reqs","padded_reqs","real_tokens","padded_tokens","prefill_reqs","decode_reqs","graph")))
        membership.append(tuple(slots.get(r) for r in ids))
        if all(k in event for k in ("slot_tokens","slot_computed","slot_prefill")):
            if not all(len(event[k])==len(ids) for k in ("slot_tokens","slot_computed","slot_prefill")):
                raise ValueError("physical forward slot count mismatch")
            if sum(event["slot_tokens"])!=event["real_tokens"]:raise ValueError("physical forward token count mismatch")
            work.append(tuple(zip(event["slot_tokens"],event["slot_computed"],event["slot_prefill"])))
    outputs=tuple(tuple(q["tokens"]) for role in ("peers","donors") for q in arm[role])
    cache={}
    for role in ("peers","donors"):
        observations=[]
        for q in arm[role]:
            values={(e["tokens"],e["prompt"]) for e in hits[q["id"]] if q["arr"]<=e["t"]<=q["end"]}
            observations.append(next(iter(values)) if len(values)==1 else None)
        cache[role]=observations
    resident=None
    if cache["donors"] and all(v is not None for v in cache["donors"]):
        targets=[arm["S"] if i%2 else arm["L"] for i in range(len(cache["donors"]))]
        resident=all(v==(target,target+1) for v,target in zip(cache["donors"],targets))
    return dict(geometry=geometry,membership=membership,work=work,complete=bool(group) and seen==set(slots),outputs=outputs,
                peers=cache["peers"],donors_resident=resident,tag=arm["tag"],h2d=delta(arm["before"],arm["after"],"kv_offload_load_bytes_total"))

def run():
    stages=[];gpu=[];meta=[];shortcuts=[];origins=[];slices=[];batches=[];separations=[];routes=[];forward_pairs=[]
    pending=[]
    selected,_=wave_inventory(raw)
    full_load={}
    for folder in raw.glob("v2-*"):
        if not (folder/".verified").exists() or not (folder/"config.json").exists():continue
        cfg=get(folder/"config.json")
        for file in folder.glob("imports-*.jsonl"):
            for row in jsonl(file):
                origins.append(dict(run=folder.name,mode=cfg["mode"],rep=cfg["rep"],observer=int(cfg["observe"]),**row))
        configs=[p for p in folder.rglob("joins.jsonl") if p.parent in selected]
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
        sequences=defaultdict(dict);local_hits=defaultdict(list)
        for e in events:
            if e["kind"]=="gpu_hit":local_hits[rid(e["rid"])].append(e)
        for w in arms:
            group=physical[w["tag"]]
            if not group:continue
            sequences[w["B"],w["L"],w["S"],w["background"]][w["arm"]]=physical_sequence(w,group,local_hits)
            donors={r["id"] for r in w["donors"]};peers={r["id"] for r in w["peers"]}
            coverage=set.union(*(ids for e,ids in group))
            batches.append(dict(**run_key,B=w["B"],L=w["L"],S=w["S"],background=w["background"],arm=w["arm"],
                batches=len(group),mixed=sum(bool(m & donors and m & peers) for e,m in group),
                donors_only=sum(bool(m) and m<=donors for e,m in group),peers_only=sum(bool(m) and m<=peers for e,m in group),
                expected=len(donors|peers),seen=len(coverage & (donors|peers)),extra=len(coverage-(donors|peers)),
                live_tokens=sum(e["real_tokens"] for e,m in group),padded_tokens=sum(e["padded_tokens"] for e,m in group)))
        for (b,l,s,bg),block in sequences.items():
            for arm,ref in (("restore","resident"),("restore","split"),("pure_dma","peer_only"),("resident_dma","resident"),("restore","resident_dma")):
                if arm not in block or ref not in block:continue
                a,c=block[arm],block[ref]
                verified=a["complete"] and c["complete"]
                geometry=a["geometry"]==c["geometry"]
                members=a["membership"]==c["membership"]
                details=len(a["work"])==len(a["geometry"]) and len(c["work"])==len(c["geometry"])
                sequence_match=None
                if verified:
                    if not geometry or not members:sequence_match=False
                    elif details:sequence_match=a["work"]==c["work"]
                same_peers=(a["peers"]==c["peers"]) if all(v is not None for v in a["peers"]+c["peers"]) else None
                forward_pairs.append(dict(**run_key,B=b,L=l,S=s,background=bg,arm=arm,ref=ref,
                    tag=a["tag"],ref_tag=c["tag"],h2d_bytes=a["h2d"],ref_h2d_bytes=c["h2d"],same_peer_prefix_hits=same_peers,
                    ref_donors_gpu_resident=c["donors_resident"],
                    forwards=len(a["geometry"]),ref_forwards=len(c["geometry"]),complete=verified,same_outputs=a["outputs"]==c["outputs"],
                    same_geometry=geometry if verified else None,same_ordered_members=members if verified else None,
                    slot_work_recorded=details,matched_forward_sequence=sequence_match))
        for d in jsonl(folder/"split-ready.jsonl"):
            target={rid(r) for r in d["ready"]};sent={rid(r) for r,n in d["issued"].items() if n>0}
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
                for r,count in e["tokens"].items():
                    if count>0:sched[rid(r)].append(e)
            if e["kind"]=="execute":
                for r in e["rids"]:exe[rid(r)].append(e)
            if "job" in e:jobs[e["job"]].append(e)
        for n,v in meta_c.items():meta.append(dict(run=folder.name,mode=cfg["mode"],size=n,calls=v))
        if cfg["observe"] and cfg["mode"].startswith(("pr65519","pr70741")):
            from preset_pairs import limits,process_info
            info=process_info(folder,cfg)
            pending.extend(short_waits(arms,jobs,run_key,info["worker"],info["limit"]==limits[cfg["mode"]]))
        captures=[]
        for path in folder.glob("cupti-[0-9]*/activities.csv"):
            with (path.parent/"anchors.csv").open() as f:anchors=list(csv.DictReader(f))
            if not anchors:continue
            anchor=min(anchors,key=lambda a:int(a["hi"])-int(a["lo"]))
            offset=(int(anchor["hi"])+int(anchor["lo"]))//2-int(anchor["cupti"])
            with path.open() as f:acts=list(csv.DictReader(f))
            for a in acts:a["s"]=int(a["start"])+offset;a["e"]=int(a["end"])+offset
            captures.append(acts)
        owned_jobs=Counter()
        request_stages=defaultdict(list)
        for jid,ee in jobs.items():
            own=next((e for e in ee if e["kind"]=="load_job"),None)
            if not own:continue
            r=rid(own["rid"])
            if r not in labels:continue
            owned_jobs[r]+=1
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
            # These single-use HTTP request IDs let us match the first positive-token batch directly,
            # including synchronous admission and admission before a late native acknowledgement.
            only_job=sum(e["kind"]=="load_job" for e in by[r])==1
            first_schedule=next((e for e in sched[r] if e["end"]>=q["arr"]),{})
            admission=first_schedule if only_job and (own["sync"] or first_schedule.get("end",0)>=start) else {}
            execute=next((e for e in exe[r] if admission and e["start"]>=admission["end"]),{})
            st=dict(run=folder.name,mode=cfg["mode"],B=w["B"],bg=w["background"],arm=w["arm"],rep=cfg["rep"],rid=r,job=jid,
                    bytes=expected,poll_bytes=poll.get("byte_count"),sync=own["sync"],returned=w["returned"],arr=q["arr"],start=start,end=end,
                    poll=poll.get("t"),poll_ok=poll.get("ok"),worker=worker,notice=notice,unique_load_job=only_job,
                    first_positive_schedule=first_schedule.get("end"),admission=admission.get("end"),execute_start=execute.get("start"),
                    first=q["pub"][0][1],early_lo=early.get("lo"),early_hi=early.get("hi"),device_ms=1000*poll["device_s"] if poll.get("device_s") is not None else None)
            stages.append(st)
            request_stages[r].append(st)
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
        for arm in arms:
            if arm["arm"] not in ("restore","split"):continue
            arm_rows=[]
            for i,donor in enumerate(arm["donors"]):
                owner=donor["id"]
                rows=request_stages[owner]
                submitted=sum(j["bytes"] for j in rows)
                complete=(owned_jobs[owner]==len(rows) and all(j["poll_ok"] and j["poll_bytes"]==j["bytes"] for j in rows))
                target=(arm["S"] if i%2 else arm["L"])*131072
                decisions=[e for e in by[owner] if e["kind"]=="policy" and e.get("hit_tokens",0)>0 and "running_at_step_start" in e]
                arm_rows.append(dict(**run_key,tag=arm["tag"],B=arm["B"],L=arm["L"],S=arm["S"],arm=arm["arm"],
                    background=arm["background"],rid=owner,role="short" if i%2 else "long",requested_bytes=target,
                    submitted_bytes=submitted,sync_bytes=sum(j["bytes"] for j in rows if j["sync"]),
                    declared_jobs=owned_jobs[owner],submitted_jobs=len(rows),complete_jobs=complete,
                    positive_policy_decisions=len(decisions),positive_busy=sum(e["running_at_step_start"]>2 for e in decisions),
                    positive_sync=sum(e["allowed"] for e in decisions)))
            arm_counter=delta(arm["before"],arm["after"],"kv_offload_load_bytes_total")
            submitted=sum(x["submitted_bytes"] for x in arm_rows)
            confirmed=arm_counter==submitted and all(x["complete_jobs"] for x in arm_rows)
            for x in arm_rows:
                x.update(arm_counter_bytes=arm_counter,arm_traced_bytes=submitted,arm_reconciled=confirmed,
                         full_request=(x["submitted_bytes"]==x["requested_bytes"]) if confirmed else None)
            full_load[folder.name,arm["tag"]]=confirmed and bool(arm_rows) and all(x["full_request"] for x in arm_rows)
            routes.extend(arm_rows)
    for pair in forward_pairs:
        if pair["arm"]=="restore" and pair["ref"]=="resident":
            pair["restore_resident_verified"]=bool(full_load.get((pair["run"],pair["tag"])) and pair["ref_h2d_bytes"]==0 and
                pair["ref_donors_gpu_resident"] and pair["same_peer_prefix_hits"] and pair["same_outputs"] and pair["complete"])
    save("controlled_stages.csv.gz",stages);save("controlled_cupti.csv",gpu);save("metadata_calls.csv",meta);save("notification_pairs.csv",shortcuts)
    save("runtime_modules.csv",origins);save("software_slices.csv.gz",slices)
    save("join_model_batches.csv",batches);save("split_ready_steps.csv",separations)
    save("controlled_routes.csv",routes)
    save("physical_forward_pairs.csv",forward_pairs)
    save("software_pending_waits.csv",pending)
    print("observed admission chains / CUPTI jobs",len(stages),len(gpu))
if __name__=="__main__":run()
