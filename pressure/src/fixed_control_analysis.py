"""Audit fixed-batch counterfactuals in normal and separately observed native vLLM processes."""
from collections import defaultdict
import hashlib
import statistics

from stage_analysis import physical_sequence
from fixed_batch import inputs,input_digest
from trace_analysis import get,jsonl,raw,rid,save,wave_inventory

def verified_load(donor,load_ids,by_job):
    total=0
    for job in load_ids[donor]:
        events=by_job[job]
        submits=[e for e in events if e["kind"]=="submit" and e["h2d"]]
        polls=[e for e in events if e["kind"]=="event_polled"]
        amount=sum(int(n)*k for e in submits for n,k in e["sizes"].items())
        if not submits or len(polls)!=1 or not polls[0]["ok"] or polls[0]["byte_count"]!=amount:return None
        total+=amount
    return total

def run():
    rows=[]
    selected,_=wave_inventory(raw)
    for wave in sorted(selected):
        file=wave/"fixed-batches.jsonl"
        if not file.exists():continue
        folder=wave.parent;cfg=get(folder/"config.json")
        prime=get(wave/"counter-prime.json")
        arms=list(jsonl(file))
        per_id={q["id"]:w["tag"] for w in arms for q in w["donors"]+w["peers"]}
        hits=defaultdict(list);load_ids=defaultdict(set);by_job=defaultdict(list);physical=defaultdict(list)
        events=sorted((e for f in folder.glob("engine-*.jsonl") for e in jsonl(f)),key=lambda e:e["t"])
        for e in events:
            if e["kind"]=="gpu_hit":hits[rid(e["rid"])].append(e)
            if e["kind"]=="load_job":load_ids[rid(e["rid"])].add(e["job"])
            if "job" in e:by_job[e["job"]].append(e)
            if e["kind"]=="model_batch":
                members={rid(r) for r in e["rids"]}
                for tag in {per_id[r] for r in members if r in per_id}:physical[tag].append((e,members))
        cases=defaultdict(dict)
        for w in arms:
            expected=w["L"]*131072 if w["arm"]=="restore" else 0
            if w["expected"]!=expected or len(w["donors"])!=1 or len(w["peers"])!=w["B"]-1 or w["rep"]!=cfg["rep"]:
                raise ValueError("fixed-batch participants or expected bytes")
            sig=physical_sequence(w,physical[w["tag"]],hits)
            q=w["donors"][0];peers=w["peers"];all_q=[q,*peers]
            for prompt,response in zip(inputs(w["B"],w["L"],w["trial"]),all_q):
                if input_digest(prompt)!=response["input_sha"]:raise ValueError("fixed-batch input digest")
                if len(response["tokens"])!=8 or hashlib.sha256(str(response["tokens"]).encode()).hexdigest()!=response["sha"]:
                    raise ValueError("fixed-batch output count or digest")
            cache_key="vllm:kv_offload_load_bytes_total"
            counter=(w["after"][cache_key]-w["before"][cache_key]) if cache_key in w["before"] and cache_key in w["after"] else None
            peer_resident=all(v==(256,257) for v in sig["peers"])
            donor_hits={e["tokens"] for e in hits[q["id"]] if q["arr"]<=e["t"]<=q["end"] and e["prompt"]==w["L"]+1}
            gpu_prefix_ok=peer_resident and donor_hits=={w["L"] if w["arm"]=="resident" else 0}
            amount=verified_load(q["id"],load_ids,by_job) if cfg["observe"] else None
            sig.update(inputs=tuple(response["input_sha"] for response in all_q),counter=counter,
                measured=bool(prime["ok"] and counter==w["expected"]),owner_bytes=amount,gpu_prefix_ok=gpu_prefix_ok,
                owner_verified=bool(cfg["observe"] and gpu_prefix_ok and amount==w["expected"]),
                donor_ttft=(q["pub"][0][1]-q["arr"])/1e6,
                wall=(max(r["end"] for r in all_q)-min(r["arr"] for r in all_q))/1e6,
                peer_tct=statistics.median((r["end"]-r["arr"])/1e6 for r in peers) if peers else None)
            cases[w["B"],w["L"],w["trial"]][w["arm"]]=sig
        design={(b,l,t) for b,l in ((1,1024),(1,8192),(2,1024),(8,8192)) for t in range(3)}
        if len(arms)!=2*len(design) or set(cases)!=design or any(set(p)!={"restore","resident"} for p in cases.values()):
            raise ValueError("fixed-batch factorial incomplete")
        for (b,l,trial),pair in sorted(cases.items()):
            a,c=pair["restore"],pair["resident"]
            verified=a["complete"] and c["complete"]
            details=verified and len(a["geometry"])==len(a["work"]) and len(c["geometry"])==len(c["work"])
            same=(a["geometry"]==c["geometry"] and a["membership"]==c["membership"] and a["work"]==c["work"]) if details else None
            exact=a["inputs"]==c["inputs"] and a["outputs"]==c["outputs"]
            counter=a["measured"] and c["measured"]
            owner=a["owner_verified"] and c["owner_verified"]
            rows.append(dict(run=folder.name,rep=cfg["rep"],observer=cfg["observe"],B=b,L=l,trial=trial,
                restore_bytes=a["counter"],resident_bytes=c["counter"],restore_owner_bytes=a["owner_bytes"],resident_owner_bytes=c["owner_bytes"],
                input_output_match=exact,counters_match=counter,worker_prefix_and_bytes=owner,full_slot_data=details,
                forwards=len(a["geometry"]) if verified else None,resident_forwards=len(c["geometry"]) if verified else None,
                same_sequence=same,strict=bool(exact and counter and owner and same),
                donor_ttft_delta_ms=a["donor_ttft"]-c["donor_ttft"],wave_delta_ms=a["wall"]-c["wall"],
                peer_tct_delta_ms=a["peer_tct"]-c["peer_tct"] if b>1 else None))
    save("fixed_batch_pairs.csv",rows)
    print("fixed physical batch comparisons",len(rows),sum(x["strict"] for x in rows))

if __name__=="__main__":run()
