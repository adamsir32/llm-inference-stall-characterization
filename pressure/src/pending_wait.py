"""Attribute a short restore's pre-submission wait to the observed software job queue."""
from trace_analysis import delta,measure,rid


def train(events,expected):
    load=[e for e in events if e["kind"]=="load_job"]
    transfers=[e for e in events if e["kind"]=="transfer" and e["h2d"]]
    done=[e for e in events if e["kind"]=="event_polled"]
    pieces=sorted((e for e in events if e["kind"]=="pr_slice"),key=lambda e:e["t"])
    calls=sorted((e for e in events if e["kind"]=="submit" and e["h2d"]),key=lambda e:e["start"])
    if len(load)!=1 or load[0]["sync"] or len(transfers)!=1 or not transfers[0]["ok"]:return None
    if len(done)!=1 or not done[0]["ok"] or done[0]["byte_count"]!=expected:return None
    if not pieces or len(pieces)!=len(calls):return None
    offset=0;total=0;last=transfers[0]["start"]
    for part,call in zip(pieces,calls):
        entries=sum(call["sizes"].values())
        if not last<=part["t"]<=call["start"]<=call["end"] or call["operation"]!="swap_blocks_batch":return None
        if part["offset"]!=offset or part["entries"]!=entries or entries<=0:return None
        offset+=entries
        total+=sum(int(size)*n for size,n in call["sizes"].items())
        last=call["end"]
    if total!=expected or done[0]["t"]<last or any(p["total_entries"]!=offset for p in pieces):return None
    return dict(job=load[0]["job"],begin=transfers[0]["start"],returned=transfers[0]["end"],
                done=done[0]["t"],parts=pieces,calls=calls,total_entries=offset)


def short_waits(arms,jobs,run_key,worker_sha,active_limits):
    owners={};lifetimes={}
    for job,events in jobs.items():
        for event in events:
            if event["kind"]=="load_job":
                owners.setdefault(rid(event["rid"]),[]).append(job)
                end=next((e["t"] for e in events if e["kind"]=="event_polled"),None)
                lifetimes[job]=(event["t"],end)
    records=[]
    for arm in arms:
        if arm["arm"]!="restore" or len(arm["donors"])!=2:continue
        demands=[arm["L"]*131072,arm["S"]*131072]
        ids=[owners.get(q["id"],[]) for q in arm["donors"]]
        measured=delta(arm["before"],arm["after"],"kv_offload_load_bytes_total")
        row=dict(**run_key,tag=arm["tag"],B=arm["B"],L=arm["L"],S=arm["S"],background=arm["background"],
                 worker_sha=worker_sha,loaded_limits=active_limits,expected_bytes=sum(demands),
                 measured_bytes=measured,short_rid=arm["donors"][1]["id"],verified=False)
        records.append(row)
        if not worker_sha or not active_limits or measured!=sum(demands) or any(len(matches)!=1 for matches in ids):continue
        long,short=[train(jobs[j[0]],size) for j,size in zip(ids,demands)]
        if not long or not short:continue
        a=short["returned"];b=short["calls"][0]["start"]
        parts=long["parts"];calls=long["calls"]
        visible=[(p,c) for p,c in zip(parts,calls) if a<=p["t"]<=c["end"]<=b]
        other=[j for j,(start,end) in lifetimes.items() if j not in (long["job"],short["job"])
               and start<b and (end is None or end>a)] if b>a else []
        wall=measure((c["start"],c["end"]) for _,c in visible)/1e6
        first=arm["donors"][1]["pub"][0][1]
        if not arm["returned"]<=short["begin"]<=a<=first or not b<=first:
            raise ValueError("worker and client restore clocks out of order")
        row.update(verified=True,long_job=long["job"],short_job=short["job"],short_handoff_end=a,
                   first_short_submit=b,last_long_submit_end=calls[-1]["end"],
                   short_host_wait_ms=max(0,b-a)/1e6,tool_to_short_token_ms=(first-arm["returned"])/1e6,
                   long_entries=long["total_entries"],short_entries=short["total_entries"],long_slices=len(parts),
                   short_slices=len(short["parts"]),long_slices_in_wait=len(visible),
                   long_slices_with_one_follower=sum(p["other_pending"]==1 for p,_ in visible),
                   long_entries_in_wait=sum(p["entries"] for p,_ in visible),
                   long_backend_union_in_wait_ms=wall,other_live_loads=len(other),
                   all_long_submitted_first=calls[-1]["end"]<=b)
    return records
