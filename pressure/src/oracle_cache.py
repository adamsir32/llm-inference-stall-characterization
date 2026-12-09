"""Offline upper bound on unit-block hit count, with compulsory misses and cold-wave resets. Single KV group."""
import collections
import gzip
import hashlib
import heapq
import json
from pathlib import Path
import re
import bisect
import statistics
from trace_analysis import raw,root,tables,jsonl,get,rid,save,measure,clip,isolated_bandwidths
from cache_prefix import replay

def ideal(seq,following,cap):
    hits=bytearray(len(seq))
    if cap<=0:return hits
    owners={};heap=[];inf=len(seq)+1
    for i,(key,future) in enumerate(zip(seq,following)):
        if key in owners:hits[i]=1
        elif len(owners)>=cap:
            while heap and owners.get(heap[0][1])!=-heap[0][0]:heapq.heappop(heap)
            if not heap or future>=-heap[0][0]:continue
            _,victim=heapq.heappop(heap);owners.pop(victim)
        if future==inf:
            owners.pop(key,None);continue
        owners[key]=future;heapq.heappush(heap,(-future,key))
        if len(heap)>max(8192,4*len(owners)):
            heap=[(-t,k) for k,t in owners.items()];heapq.heapify(heap)
    return hits

def lru(seq,capacity):
    held=collections.OrderedDict();h=0
    for k in seq:
        if k in held:h+=1;held.move_to_end(k)
        else:
            held[k]=None
            if len(held)>capacity:held.popitem(last=False)
    return h

def recompute_curves(layouts):
    bins=collections.defaultdict(list);trials=[]
    for folder in raw.iterdir():
        if not (folder/"done.json").exists():continue
        for path in [folder/"recompute.jsonl",*folder.glob("wave-*/recompute.jsonl")]:
            if not path.exists():continue
            cfg=get(folder/"config.json")
            layout=layouts.get(folder.name)
            assert cfg["cpu"]==0 and cfg["mode"] in ("gpu","gpumatched")
            source=path.parent/"calibration-source.py"
            module_sha=hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None
            for row in jsonl(path):
                cold,hot=row["cold"],row["hot"]
                exact=len(cold["tokens"])==len(hot["tokens"])==1 and cold["tokens"]==hot["tokens"] and cold["sha"]==hot["sha"]
                delta=((cold["pub"][0][1]-cold["arr"])-(hot["pub"][0][1]-hot["arr"]))/1e6
                evidence={}
                stats=row.get("prefix_stats")
                if stats is not None:
                    if not module_sha or row["calibration_module_sha256"]!=module_sha:raise ValueError("calibration source digest")
                    for arm,a,b in (("cold","before","between"),("hot","between","after")):
                        for field in ("hits","queries"):
                            start,end=stats[a][field],stats[b][field]
                            evidence[arm+"_"+field]=end-start if start is not None and end is not None else None
                length=row["length"]
                cache_verified=(evidence.get("cold_queries")==evidence.get("hot_queries")==length+1 and
                                evidence.get("cold_hits")==0 and evidence.get("hot_hits")==length)
                trials.append(dict(run=folder.name,rep=row["rep"],mode=cfg["mode"],gpu_layout=layout,
                                   observer=cfg["observe"],tokens=length,trial=row["trial"],match=exact,
                                   cache_observed=stats is not None,cache_verified=cache_verified,cold_minus_hot_ms=delta,**evidence))
                if exact and cache_verified and layout and not cfg["observe"]:bins[layout,length,row["rep"],folder.name].append(delta)
    save("recompute_calibration.csv",trials)
    by_length=collections.defaultdict(list)
    by_seed=collections.defaultdict(list)
    for (layout,length,seed,_),values in bins.items():by_seed[layout,length,seed].append(statistics.median(values))
    for (layout,length,_),values in by_seed.items():by_length[layout,length].append(statistics.median(values))
    curves=collections.defaultdict(lambda:{0:0.})
    points=[]
    for (layout,length),values in sorted(by_length.items()):
        midpoint=statistics.median(values)
        points.append(dict(gpu_layout=layout,tokens=length,independent_seeds=len(values),median_ms=midpoint,
                           seed_min_ms=min(values),seed_max_ms=max(values),used=len(values)>=3))
        if len(values)>=3:curves[layout][length]=max(0.,midpoint)
    save("recompute_curve_points.csv",points)
    seed_curves=collections.defaultdict(dict)
    for (layout,length,seed),values in by_seed.items():
        if length in curves.get(layout,{}):
            seed_curves[layout].setdefault(seed,{0:0.})[length]=max(0.,statistics.median(values))
    return curves,seed_curves

def estimate(curve,length):
    levels=sorted(curve);upper=bisect.bisect_left(levels,length)
    if upper==len(levels):return None
    if levels[upper]==length:return curve[length]
    a,b=levels[upper-1:upper+1]
    return curve[a]+(curve[b]-curve[a])*(length-a)/(b-a)

if __name__=="__main__":
    import csv
    if not (tables/"requests.csv.gz").exists():raise RuntimeError("run trace_analysis first")
    grouped=collections.defaultdict(dict)
    milestones=collections.defaultdict(dict)
    with gzip.open(tables/"requests.csv.gz","rt",encoding="utf8") as f:
        for r in csv.DictReader(f):
            key=tuple(int(r[n]) for n in ("B","N","gap","wait"))
            grouped[r["run"]][r["rid"]]=(key,int(r["arr"]),int(r["end"]))
            if r["final_usage"]=="1":
                first=int(r["arr"])+round(float(r["ttft"])*1e6) if r["ttft"] else None
                milestones[r["run"]][r["rid"]]=(first,int(r["end"]))
    jobs=collections.defaultdict(list);load_count=collections.Counter()
    with gzip.open(tables/"transfers.csv.gz","rt",encoding="utf8") as f:
        for j in csv.DictReader(f):
            if j["h2d"]=="1":
                key=(j["run"],j["rid"])
                load_count[key]+=1
                if j["admission"]:jobs[key].append((int(j["start"]),int(j["admission"])))
    selection=root/"raw/layout-selection.json"
    layouts={"v2-"+v["attempt"]:v["gpu_layout"] for v in get(selection)} if selection.exists() else {}
    curves,seed_curves=recompute_curves(layouts);rows=[];decisions=[];prefix_rows=[]
    h_rate,_=isolated_bandwidths()
    for tag,requests in grouped.items():
        folder=raw/tag;cfg=get(folder/"config.json");by=collections.defaultdict(list);first_gpu_query={}
        layout=layouts.get(tag)
        curve=curves.get(layout,{0:0.})
        for file in folder.glob("engine-*.jsonl"):
            for e in jsonl(file):
                if e["kind"]=="prompt_pages" and rid(e["rid"]) in requests:
                    identity=rid(e["rid"])
                    by[requests[identity][0]].append((e["t"],identity,e["ids"]))
                if e["kind"]=="gpu_hit":
                    identity=rid(e["rid"])
                    first_gpu_query[identity]=min(e["t"],first_gpu_query.get(identity,e["t"]))
        for (b,n,g,w),reqs in by.items():
            ordered=sorted(reqs)
            if len({r for _,r,_ in ordered})!=len(ordered):raise ValueError("duplicate initial request page trace")
            seq=[k for _,_,pages in ordered for k in pages]
            if not seq:continue
            inf=len(seq)+1;seen={};nxt=[inf]*len(seq)
            for i in range(len(seq)-1,-1,-1):nxt[i]=seen.get(seq[i],inf);seen[seq[i]]=i
            runtime=folder/"runtime.json"
            actual_tokens=get(runtime).get("kv_tokens") if runtime.exists() else None
            if actual_tokens is None and cfg["mode"]=="auto":
                continue
            gpu=actual_tokens//16 if actual_tokens is not None else cfg["gpu"]*512
            cpu=cfg["cpu"]*512
            for row in replay(ordered,milestones[tag],gpu,cpu,first_gpu_query):
                prefix_rows.append(dict(run=tag,rep=cfg["rep"],mode=cfg["mode"],B=b,N=n,gap=g,wait=w,
                                        gpu_pages=gpu,cpu_pages=cpu,**row))
            ghits=ideal(seq,nxt,gpu);bhits=ideal(seq,nxt,gpu+cpu)
            gh=sum(ghits);both=sum(bhits)
            assert 0<=gh<=both<=len(seq)-len(seen)
            cpu_need=(both-gh)*2**21;compulsory=len(seq)-both
            offset=0
            for _,r,pages in ordered:
                end=offset+len(pages);ng=sum(ghits[offset:end]);na=sum(bhits[offset:end])
                if ng>na:raise ValueError("inconsistent cache stack")
                ext=na-ng;offset=end
                # Page service demand and observed own-request wait are different denominators.
                dma=ext*2**21/(h_rate*1e6);compute=estimate(curve,ext*16)
                per_seed=[]
                if ext and compute is not None:
                    levels=sorted(curve);upper=bisect.bisect_left(levels,ext*16)
                    nodes=[levels[upper]] if levels[upper]==ext*16 else levels[upper-1:upper+1]
                    for seed_curve in seed_curves[layout].values():
                        if all(n in seed_curve for n in nodes):per_seed.append(estimate(seed_curve,ext*16))
                _,arr,done=requests[r]
                observed=measure(clip(jobs[tag,r],[(arr,done)]))/1e6
                cost=min(dma,compute) if compute is not None else None
                complete_wait=len(jobs[tag,r])==load_count[tag,r]
                decisions.append(dict(run=tag,B=b,N=n,gap=g,wait=w,rid=r,gpu_layout=layout,gpu_hit_pages=ng,
                        cpu_only_pages=ext,compulsory_pages=len(pages)-na,ideal_dma_ms=dma,
                        modeled_recompute_ms=compute,choice_ms=cost,own_observed_wait_ms=observed,
                        extra_load_ms_to_tie=compute-dma if ext and compute is not None else None,
                        cost_seed_count=len(per_seed),dma_faster_seeds=sum(dma<v for v in per_seed),
                        recompute_seed_min_ms=min(per_seed,default=None),recompute_seed_max_ms=max(per_seed,default=None),
                        observed_load_jobs=load_count[tag,r],jobs_with_admission=len(jobs[tag,r]),
                        direct_wait_opportunity_ms=max(0.,observed-cost) if cost is not None and complete_wait else None))
            rows.append(dict(run=tag,rep=cfg["rep"],mode=cfg["mode"],gpu=cfg["gpu"],cpu=cfg["cpu"],gpu_pages=gpu,cpu_pages=cpu,B=b,N=n,gap=g,wait=w,
                             prompts=len(reqs),page_references=len(seq),unique=len(seen),lru_gpu_hits=lru(seq,gpu),clairvoyant_gpu_hits=gh,
                             clairvoyant_any_hits=both,external_opportunities=both-gh,pci_seconds_if_all_loaded=cpu_need/(h_rate*1e9),
                             compulsory_or_evicted_misses=compulsory))
    save("oracle_cache.csv",rows);save("oracle_decisions.csv.gz",decisions);print("cache reference waves",len(rows))
    save("oracle_prefix_replay.csv.gz",prefix_rows)
