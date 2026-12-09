"""Compare two configurations of the same loaded worker patch on the same restoration trial."""
from collections import defaultdict
import csv
import hashlib
import statistics
from comparisons import interval
from hardware_analysis import request_metrics
from trace_analysis import delta,get,jsonl,raw,save,tables,wave_inventory


limits={
    "pr65519":(128,None),"pr65519default":(8192,None),
    "pr70741":(128,512),"pr70741mid":(1024,4096),"pr70741default":(8192,16384),
}
pairs=[("pr65519","pr65519default"),("pr70741","pr70741default"),
       ("pr70741mid","pr70741default"),("pr70741","pr70741mid")]


def process_info(path,cfg):
    events=[e for f in path.glob("imports-*.jsonl") for e in jsonl(f)]
    modules={e["sha256"] for e in events if e["kind"]=="module" and e["name"]=="vllm.v1.kv_offload.cpu.gpu_worker" and e["overlay"]}
    active={(e["submit_limit"],e["outstanding_limit"]) for e in events
            if e["kind"]=="handler" and e["h2d"] and (e["submit_limit"] or 0)>0}
    build=get(path/"build.json") if (path/"build.json").exists() else {}
    options=cfg.get("process_options",{})
    other={k:v for k,v in options.items() if k not in ("VLLM_KV_OFFLOAD_MAX_LOAD_SUBMIT_DESCRIPTORS",
                                                       "VLLM_KV_OFFLOAD_MAX_LOAD_INFLIGHT_DESCRIPTORS","relay_connection_limit")}
    return dict(worker=next(iter(modules)) if len(modules)==1 else None,limit=next(iter(active)) if len(active)==1 else None,
                client=build.get("source_files",{}).get("admissions.py"),args=cfg["args"],other=other,waves=cfg["waves"])


def metrics(arm):
    peers=[request_metrics(q) for q in arm["peers"]]
    donors=arm["donors"]
    return dict(long_ms=(donors[0]["pub"][0][1]-arm["returned"])/1e6,
                short_ms=(donors[1]["pub"][0][1]-arm["returned"])/1e6,
                long_ttft_ms=(donors[0]["pub"][0][1]-donors[0]["arr"])/1e6,
                short_ttft_ms=(donors[1]["pub"][0][1]-donors[1]["arr"])/1e6,
                wave_ms=(max(q["end"] for q in arm["peers"])-min(q["arr"] for q in arm["peers"]))/1e6,
                itl95_ms=statistics.median(v["itl95"] for v in peers))


def run():
    selected,_=wave_inventory(raw); trials={};records=[];summaries=[]
    waits={}
    pending=tables/"software_pending_waits.csv"
    if pending.is_file():
        with pending.open(newline="") as stream:
            for item in csv.DictReader(stream):
                if item["verified"]!="True":continue
                key=(item["run"],item["tag"])
                if key in waits:raise ValueError("duplicate verified short-job wait")
                waits[key]=float(item["short_host_wait_ms"])
    for wave in sorted(selected):
        path=wave.parent;cfg=get(path/"config.json");mode=cfg["mode"]
        if mode not in limits or not (wave/"joins.jsonl").exists():continue
        info=process_info(path,cfg);prior=[]
        for arm in jsonl(wave/"joins.jsonl"):
            if arm["arm"]=="restore":
                key=(mode,cfg["rep"],cfg["observe"],cfg["gpu"],cfg["cpu"],arm["B"],arm["L"],arm["S"],arm["background"])
                if key in trials:raise ValueError("duplicate within-patch trial")
                trials[key]=(path.name,info,tuple(prior),arm)
            prior.append(arm["tag"])
    for (mode,*settings),(name,info,history,arm) in trials.items():
        rep,obs,gpu,cpu,b,l,s,bg=settings
        for target,ref in pairs:
            ref_key=(ref,*settings)
            if target!=mode or ref_key not in trials:continue
            other,control,prior,base=trials[ref_key]
            # These settings have exactly one long and one short returning request.
            if len(arm["donors"])!=2 or len(base["donors"])!=2:continue
            one=arm["donors"]+arm["peers"];two=base["donors"]+base["peers"]
            same_slots=len(one)==len(two)==b+2 and [q["id"] for q in one]==[q["id"] for q in two]
            hashes=all(hashlib.sha256(str(q["tokens"]).encode()).hexdigest()==q["sha"] for q in one+two)
            if not hashes:raise ValueError("stored preset output digest mismatch")
            differing=sum(x["sha"]!=y["sha"] for x,y in zip(one,two))
            donor_diff=sum(x["sha"]!=y["sha"] for x,y in zip(arm["donors"],base["donors"]))
            outputs=same_slots and differing==0
            lengths=(same_slots and all(len(q["tokens"])==(12 if i<2 else 48)
                                        for requests in (one,two) for i,q in enumerate(requests)))
            expected=(l+s)*131072
            measured=[delta(a["before"],a["after"],"kv_offload_load_bytes_total") for a in (arm,base)]
            row=dict(mode=mode,reference=ref,run=name,ref_run=other,rep=rep,observer=int(obs),gpu=gpu,cpu=cpu,
                     B=b,L=l,S=s,background=bg,expected_bytes=expected,actual_bytes=measured[0],ref_bytes=measured[1],
                     same_outputs=outputs,full_lengths=lengths,differing_slots=differing,differing_donors=donor_diff,slots=len(one),
                     store_bytes=delta(arm["before"],arm["after"],"kv_offload_store_bytes_total"),
                     ref_store_bytes=delta(base["before"],base["after"],"kv_offload_store_bytes_total"),
                     same_args=info["args"]==control["args"] and info["other"]==control["other"],
                     same_generator=bool(info["client"] and info["client"]==control["client"]),
                     worker_sha=info["worker"],ref_worker_sha=control["worker"],
                     loaded_limits=info["limit"]==limits[mode] and control["limit"]==limits[ref],
                     submit=limits[mode][0],ref_submit=limits[ref][0],inflight=limits[mode][1],ref_inflight=limits[ref][1],
                     same_history=info["waves"]==control["waves"] and history==prior,prior_trials=len(history),ref_prior_trials=len(prior))
            same_restore_protocol=bool(lengths and row["same_args"] and row["same_generator"] and row["loaded_limits"] and
                                row["same_history"] and info["worker"] and info["worker"]==control["worker"] and
                                arm["expected"]==base["expected"]==expected and measured==[expected,expected])
            row["fixed_length_audited"]=same_restore_protocol and row["store_bytes"] is not None and row["store_bytes"]==row["ref_store_bytes"]
            wait,ref_wait=waits.get((name,arm["tag"])),waits.get((other,base["tag"]))
            row["verified_wait_pair"]=bool(obs and same_restore_protocol and wait is not None and ref_wait is not None)
            if row["verified_wait_pair"]:
                row.update(host_wait_ms=wait,ref_host_wait_ms=ref_wait,delta_host_wait_ms=wait-ref_wait)
            row["audited"]=row["fixed_length_audited"] and outputs
            actual,reference=metrics(arm),metrics(base)
            for k in actual:
                row[k]=actual[k]
                row["ref_"+k]=reference[k]
                row["delta_"+k]=actual[k]-reference[k]
            records.append(row)
    by=defaultdict(list)
    fields=("mode","reference","observer","gpu","cpu","B","L","S","background")
    for row in records:
        settings=tuple(row[k] for k in fields)
        if row["verified_wait_pair"]:by[(*settings,"verified_host_wait")].append(row)
        if row["fixed_length_audited"]:
            by[(*settings,"fixed_length")].append(row)
            if row["audited"]:by[(*settings,"identical_tokens")].append(row)
    for key,values in by.items():
        seeds={r["rep"] for r in values}
        if len(seeds)!=len(values):raise ValueError("duplicate preset comparison seed")
        row=dict(zip((*fields,"cohort"),key),processes=len(seeds),
                 exact_processes=sum(r["same_outputs"] for r in values),differing_slots=sum(r["differing_slots"] for r in values))
        trace=[v for v in values if v["verified_wait_pair"]]
        if trace:
            waits_ms=[v["delta_host_wait_ms"] for v in trace]
            row.update(wait_processes=len(trace),wait_seeds=",".join(str(v["rep"]) for v in sorted(trace,key=lambda x:x["rep"])),
                       wait_confirmations=sum(v["rep"] in (0,1) for v in trace),wait_increases=sum(v>0 for v in waits_ms),
                       delta_host_wait_ms=statistics.mean(waits_ms),
                       unequal_writebacks=sum(v["store_bytes"] is not None and v["ref_store_bytes"] is not None
                                              and v["store_bytes"]!=v["ref_store_bytes"] for v in trace),
                       unknown_writebacks=sum(v["store_bytes"] is None or v["ref_store_bytes"] is None for v in trace))
            row["host_wait_low"],row["host_wait_high"]=interval(waits_ms) if len(trace)>=3 else (None,None)
        for k in ("long_ms","short_ms","long_ttft_ms","short_ttft_ms","wave_ms","itl95_ms"):
            samples=[r["delta_"+k] for r in values]
            row["delta_"+k]=statistics.mean(samples)
            row[k+"_low"],row[k+"_high"]=interval(samples) if len(seeds)>=3 else (None,None)
        summaries.append(row)
    save("preset_pairs.csv",records);save("preset_intervals.csv",summaries)


if __name__=="__main__":run()
