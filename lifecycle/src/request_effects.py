"""Pair controlled donors and peers individually, including staggered short-after-long and budget interventions."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parents[1];tables=root/"tables";raw=root/"raw"
def q(x,p):
    if not x:return None
    x=sorted(x);point=p*(len(x)-1);i=int(point)
    return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(point-i)
def write(name,rows):
    if not rows:return
    with gzip.open(tables/(name+".csv.gz"),"wt",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def metrics(req,clock):
    ticks=req["pub"];itls=[(b[1]-a[1])/1e6 for a,b in zip(ticks,ticks[1:]) if b[0]==a[0]+1]
    return dict(ttft=(ticks[0][1]-req["arr"])/1e6,tct=(req["end"]-req["arr"])/1e6,
                itl_median=q(itls,.5),itl_p95=q(itls,.95),itl_max=max(itls,default=None),arrival_after_release=(req["arr"]-clock)/1e6)
rows=[];bw=[];pol=defaultdict(dict)
for path in sorted(raw.glob("*/*/controlled.jsonl")):
    tag=path.parent.relative_to(raw).as_posix();groups=defaultdict(dict)
    for r in map(json.loads,path.open(encoding="utf8")):
        key=r["B"],json.dumps(r["config"]),r.get("background","decode"),r["rep"]
        groups[key][r["arm"]]=r
        h="vllm:kv_offload_load_bytes_total";d="vllm:kv_offload_store_bytes_total"
        if r["arm"]=="restore" and "obs0/" in tag and tag.startswith(("native-8G-","budget-8G-")):
            pol[key][tag.split("-")[0]]=r
        bw.append(dict(run=tag,case=r["key"],background=key[2],arm=r["arm"],rep=r["rep"],expected=r["expected"],
                    load_bytes=r["after"].get(h,0)-r["before"].get(h,0) if h in r["after"] and h in r["before"] else None,
                    store_bytes=r["after"].get(d,0)-r["before"].get(d,0) if d in r["after"] and d in r["before"] else None))
    for (B,config,bg,rep),g in groups.items():
        if not {"resident","restore"}<=g.keys():continue
        base,rest=g["resident"],g["restore"]
        def load(r):
            key="vllm:kv_offload_load_bytes_total"
            if key in r["before"] and key in r["after"]:return r["after"][key]-r["before"][key]
        for who in ("donors","peers"):
            for index,(x,y) in enumerate(zip(base[who],rest[who])):
                ma,mb=metrics(x,base["tool_return"]),metrics(y,rest["tool_return"])
                rows.append(dict(run=tag,rep=rep,B=B,background=bg,config=config,role=who,index=index,
                    equal_output=x["tokens"]==y["tokens"],expected_bytes=rest["expected"],exact_bytes=load(rest)==rest["expected"] and load(base)==0,
                    resident_ttft_ms=ma["ttft"],restored_ttft_ms=mb["ttft"],resident_arrival_offset=ma["arrival_after_release"],
                    restored_arrival_offset=mb["arrival_after_release"],**{k+"_delta_ms":mb[k]-ma[k] if mb[k] is not None and ma[k] is not None else None for k in ma if k!="arrival_after_release"}))
write("controlled_request_effects",rows);write("directional_wave_bytes",bw)
out=[]
for (B,config,bg,rep),g in pol.items():
    if set(g)!={"native","budget"}:continue
    a,b=g["native"],g["budget"];h="vllm:kv_offload_load_bytes_total"
    def verified(r):return h in r["before"] and h in r["after"] and r["after"][h]-r["before"][h]==r["expected"]
    def stats(r):
        bgreq=r["peers"];fg=r["donors"];start=min(x["arr"] for x in bgreq);end=max(x["end"] for x in bgreq+fg)
        return dict(donor_ttft=median(metrics(x,r["tool_return"])["ttft"] for x in fg),last_peer_ms=(max(x["end"] for x in bgreq)-start)/1e6,
                    wave_ms=(end-start)/1e6,throughput=sum(len(x["tokens"]) for x in bgreq+fg)*1e9/(end-start))
    av,bv=stats(a),stats(b)
    out.append(dict(B=B,rep=rep,background=bg,config=config,matched_bytes=verified(a) and verified(b),
                matched_all_output=all(x["tokens"]==y["tokens"] for role in ("donors","peers") for x,y in zip(a[role],b[role])),
                **{k+"_budget_minus_async":bv[k]-av[k] for k in av}))
write("budget_policy_effects",out)
print(len(rows),"request pairs",len(out),"inter-policy pairs")
