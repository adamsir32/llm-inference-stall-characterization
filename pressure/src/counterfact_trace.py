"""Verify injected H2D ownership, device activity and local KV hits in the counterfactual observer."""
from collections import defaultdict
import csv
from trace_analysis import clip,get,jsonl,measure,raw,rid,save,union


def stream_identity(marker,activities,low,high):
    if not marker["ok"]:return None
    copies=[e for e in activities if e["kind"]=="copy" and e["name"]=="1" and e["bytes"]==marker["bytes"]]
    if len(copies)!=1:return None
    copy=copies[0]
    calls=[e for e in activities if e["kind"] in ("runtime","driver") and "memcpy" in e["name"].lower()
           and e["corr"]==copy["corr"] and marker["start"]<=e["start"]+low and e["end"]+high<=marker["end"]]
    return copy["stream"] if calls else None


def match_part(submit,activities,offset_low,offset_high,stream):
    copy_by_id=defaultdict(list)
    for e in activities:
        if e["kind"]=="copy" and e["name"]=="1" and e["stream"]==stream:copy_by_id[e["corr"]].append(e)
    possible=set();definite=set()
    for e in activities:
        if (e["kind"] not in ("driver","runtime") or "memcpy" not in e["name"].lower() or
            e["corr"] not in copy_by_id):continue
        lo=submit["start"]-e["start"];hi=submit["end"]-e["end"]
        if max(lo,offset_low)<=min(hi,offset_high):possible.add(e["corr"])
        if lo<=offset_low<=offset_high<=hi:definite.add(e["corr"])
    copies=[e for corr in definite for e in copy_by_id[corr]]
    amount=sum(e["bytes"] for e in copies)
    verified=bool(definite and definite==possible and amount==submit["bytes"] and len({e["stream"] for e in copies})==1)
    return copies,definite,verified


def run():
    rows=[];windows=[]
    for folder in raw.glob("v2-*"):
        traces=sorted(folder.glob("cupti-counterfactual-*/activities.csv"))
        if not traces or not (folder/"done.json").exists():continue
        cfg=get(folder/"config.json")
        assert cfg["mode"]=="counterfact" and cfg["observe"]
        trials={w["tag"]:w for p in folder.glob("wave-*/joins.jsonl") for w in jsonl(p)}
        worker=defaultdict(list);hits=defaultdict(list)
        for e in jsonl(folder/"counterfact.jsonl"):worker[e["tag"]].append(e)
        for p in folder.glob("engine-*.jsonl"):
            for e in jsonl(p):
                if e["kind"]=="gpu_hit":hits[rid(e["rid"])].append((e["tokens"],e["prompt"]))
        for path in traces:
            tag=path.parent.name.removeprefix("cupti-counterfactual-");w=trials[tag]
            logs=worker[tag]
            openings=[e for e in logs if e["kind"]=="capture_open"]
            if len(openings)!=1 or sum(e["kind"]=="capture_close" for e in logs)!=1:continue
            with (path.parent/"anchors.csv").open() as f:anchors=list(csv.DictReader(f))
            if not anchors:continue
            low=min(int(a["lo"])-int(a["cupti"]) for a in anchors)
            high=max(int(a["hi"])-int(a["cupti"]) for a in anchors)
            offset=(low+high)//2;uncertainty=max(high-offset,offset-low)
            with path.open() as f:activities=list(csv.DictReader(f))
            for e in activities:
                for k in ("start","end","thread","bytes"):e[k]=int(e[k])
            markers=[e for e in logs if e["kind"]=="stream_marker"]
            stream=stream_identity(markers[0],activities,low,high) if len(markers)==1 else None
            kernels=union((e["start"]+offset,e["end"]+offset) for e in activities if e["kind"]=="kernel")
            peer_active=union((q["arr"]+uncertainty,q["end"]-uncertainty) for q in w["peers"])
            submits=[e for e in logs if e["kind"]=="submitted"]
            targets=[w["L"]*131072,w["S"]*131072] if w["arm"] in ("pure_dma","resident_dma") else []
            checked=sum(e["bytes"] for e in logs if e["kind"]=="verified" and e["ok"])
            plan=[(e["index"],e["bytes"],e["due"]) for e in submits]==[(i,b,w["returned"]+4_000_000*i) for i,b in enumerate(targets)]
            peer_hits=sum(hits[q["id"]]==[(256,257)] for q in w["peers"])
            donor_hits=sum(hits[q["id"]]==[(n,n+1)] for q,n in zip(w["donors"],(w["L"],w["S"])))
            base=dict(run=folder.name,rep=cfg["rep"],tag=tag,arm=w["arm"],B=w["B"],L=w["L"],S=w["S"])
            used=set();parts=[]
            for s in submits:
                copies,ids,valid=match_part(s,activities,low,high,stream)
                if used.intersection(ids):raise ValueError("one CUPTI correlation linked to two control submissions")
                used.update(ids)
                ranges=union((e["start"]+offset,e["end"]+offset) for e in copies)
                parts.append(ranges if valid else None)
                rows.append(dict(**base,index=s["index"],expected_bytes=s["bytes"],observed_bytes=sum(e["bytes"] for e in copies),
                    correlations=len(ids),activities=len(copies),byte_match=valid,anchor_uncert_us=uncertainty/1000,
                    device_from_due_ms=(ranges[0][0]-s["due"])/1e6 if valid else None,
                    last_device_from_due_ms=(ranges[-1][1]-s["due"])/1e6 if valid else None))
            private_bytes=sum(e["bytes"] for e in activities if e["kind"]=="copy" and e["name"]=="1" and e["stream"]==stream)
            good=(stream is not None and plan and all(p is not None for p in parts)
                  and checked==sum(targets) and private_bytes==sum(targets)+markers[0]["bytes"])
            spans=union(pair for p in parts if p for pair in p)
            with_peers=clip(spans,peer_active)
            windows.append(dict(**base,collector_sha256=openings[0]["collector_sha256"],anchor_uncert_us=uncertainty/1000,
                plan_match=plan,expected_bytes=sum(targets),content_checked_bytes=checked,device_match=good,
                marker_stream=stream,marker_bytes=markers[0]["bytes"] if len(markers)==1 else None,stream_h2d_bytes=private_bytes,
                peer_count=len(w["peers"]),peer_full_gpu_hits=peer_hits,donor_count=len(w["donors"]),donor_full_gpu_hits=donor_hits,
                copy_union_ms=measure(spans)/1e6 if good else None,kernel_intersection_ms=measure(clip(spans,kernels))/1e6 if good else None,
                peer_intersection_ms=measure(with_peers)/1e6 if good else None,
                peer_kernel_intersection_ms=measure(clip(with_peers,kernels))/1e6 if good else None))
    save("counterfactual_device_parts.csv",rows);save("counterfactual_device_windows.csv",windows)


if __name__=="__main__":run()
