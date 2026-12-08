"""Offline upper bound on unit-block hit count, with compulsory misses and cold-wave resets. Single KV group."""
import collections
import gzip
import heapq
import json
from pathlib import Path
import re
from trace_analysis import raw,tables,jsonl,get,rid,save

def ideal(seq,following,cap):
    if cap<=0:return 0
    owners={};heap=[];hits=0;inf=len(seq)+1
    for i,(key,future) in enumerate(zip(seq,following)):
        if key in owners:hits+=1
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
if __name__=="__main__":
    import csv
    if not (tables/"requests.csv.gz").exists():raise RuntimeError("run trace_analysis first")
    grouped=collections.defaultdict(dict)
    with gzip.open(tables/"requests.csv.gz","rt",encoding="utf8") as f:
        for r in csv.DictReader(f):
            key=tuple(int(r[n]) for n in ("B","N","gap","wait"))
            grouped[r["run"]][r["rid"]]=key
    rows=[]
    for tag,requests in grouped.items():
        folder=raw/tag;cfg=get(folder/"config.json");by=collections.defaultdict(list)
        for file in folder.glob("engine-*.jsonl"):
            for e in jsonl(file):
                if e["kind"]=="prompt_pages" and rid(e["rid"]) in requests:
                    by[requests[rid(e["rid"])]].append((e["t"],e["ids"]))
        for (b,n,g,w),reqs in by.items():
            seq=[k for _,pages in sorted(reqs) for k in pages]
            if not seq:continue
            inf=len(seq)+1;seen={};nxt=[inf]*len(seq)
            for i in range(len(seq)-1,-1,-1):nxt[i]=seen.get(seq[i],inf);seen[seq[i]]=i
            gpu=cfg["gpu"]*512;cpu=cfg["cpu"]*512
            gh=ideal(seq,nxt,gpu);both=ideal(seq,nxt,gpu+cpu)
            assert 0<=gh<=both<=len(seq)-len(seen)
            cpu_need=(both-gh)*2**21;compulsory=len(seq)-both
            rows.append(dict(run=tag,rep=cfg["rep"],mode=cfg["mode"],gpu=cfg["gpu"],cpu=cfg["cpu"],B=b,N=n,gap=g,wait=w,
                             prompts=len(reqs),page_references=len(seq),unique=len(seen),lru_gpu_hits=lru(seq,gpu),clairvoyant_gpu_hits=gh,
                             clairvoyant_any_hits=both,external_opportunities=both-gh,pci_seconds_if_all_loaded=cpu_need/52e9,
                             compulsory_or_evicted_misses=compulsory))
    save("oracle_cache.csv",rows);print("cache reference waves",len(rows))
