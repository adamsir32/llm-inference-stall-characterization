"""Controlled request joins with different lengths, arrival phase, active batch and software path."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import random
import threading
import time
from controlled import request,reset_cache,counters,clock

loaded_source=Path(__file__).read_bytes()

def local_prefix_stats(url):
    from services import metrics
    scraped=metrics(url)
    out={}
    for name in ("queries","hits"):
        metric=f"vllm:prefix_cache_{name}_total"
        values=[v for key,v in scraped.items() if key.split("{")[0]==metric]
        out[name]=int(sum(values)) if values else None
    return out

def after_prefix_query(url,before,prompt_tokens):
    deadline=time.monotonic()+3
    while True:
        current=local_prefix_stats(url)
        if before["queries"] is None or current["queries"] is None or current["queries"]>=before["queries"]+prompt_tokens:
            return current
        if time.monotonic()>=deadline:return current
        time.sleep(.04)

def calibrate(url,out,rep,monitor=None):
    module_sha=hashlib.sha256(loaded_source).hexdigest()
    (out/"calibration-source.py").write_bytes(loaded_source)
    for length in (16,128,512,1024,4096,8192,16384,32768):
        for trial in range(3):
            if monitor:monitor()
            prompt=[8922+trial]+([173,219,301,477]*(length//4))
            reset_cache(url,False)
            before=local_prefix_stats(url)
            cold=request(url,prompt,1,f"RC-{length}-{trial}-cold")
            between=after_prefix_query(url,before,len(prompt))
            warm=request(url,prompt,1,f"RC-{length}-{trial}-hot")
            after=after_prefix_query(url,between,len(prompt))
            with (out/"recompute.jsonl").open("a") as f:
                f.write(json.dumps(dict(rep=rep,length=length,trial=trial,cold=cold,hot=warm,
                    calibration_module_sha256=module_sha,
                    prefix_stats=dict(before=before,between=between,after=after)))+"\n")

def prime_load_counter(url,out):
    prompt=[7621]+[174,217,319,499]*32
    key="vllm:kv_offload_load_bytes_total"
    reset_cache(url,True)
    cold=request(url,prompt,1,"CF-calibration-cold")
    request(url,[56,91],1,"CF-calibration-flush")
    reset_cache(url,False)
    before=counters(url)
    hot=request(url,prompt,1,"CF-calibration-restore")
    expected=(len(prompt)-1)*131072
    deadline=time.monotonic()+10
    while True:
        after=counters(url)
        measured=after[key]-before.get(key,0) if key in after else None
        if measured==expected or time.monotonic()>=deadline:break
        time.sleep(.2)
    ok=measured==expected and cold["tokens"]==hot["tokens"]
    record=dict(before=before,after=after,expected=expected,measured=measured,cold=cold,hot=hot,ok=ok)
    (out/"counter-prime.json").write_text(json.dumps(record))
    reset_cache(url,True)

def run(url,out,rep,mode):
    if mode=="fixedbatch":
        from fixed_batch import run as fixed_trials
        fixed_trials(url,out,rep)
        return
    if mode=="gpu":calibrate(url,out,rep)
    if mode=="counterfact":prime_load_counter(url,out)
    shapes=[(1,8192,16,"decode"),(8,16384,128,"decode"),(16,32768,1024,"mixed"),(32,8192,4096,"prefill"),(12,8192,128,"mixed")]
    if mode in ("native","pr65519","pr70741","adaptive","budget1024","blockmajor","splitready"):shapes.append((4,65536,4096,"decode"))
    if mode.endswith(("default","mid")):shapes=[(8,16384,128,"decode"),(16,32768,1024,"mixed")]
    arms=["resident","restore","split","peer_only"]
    if mode=="blockverify":
        shapes=[(8,16384,128,"decode")]
        arms=["resident","restore"]
    if mode=="counterfact":
        shapes=shapes[:2]
        arms=["resident","restore","peer_only","pure_dma","resident_dma"]
    jobs=[(shape,arm) for shape in shapes for arm in arms]
    random.Random(410+rep).shuffle(jobs)
    for index,((B,L,S,bg),arm) in enumerate(jobs):
        tag=f"J-{B}-{L}-{S}-{arm}"
        sizes=[L,S,L,S] if B==12 else [L,S]
        if mode=="counterfact":
            def signal(name,payload):
                path=out.parent/(name+".json")
                tmp=path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload));tmp.replace(path)
            signal("cf-spec",dict(tag=tag,lengths=[s*131072 for s in sizes]))
            request(url,[55,381],1,"CF-clear-"+tag)
        donors=[[7133+j*4]+[381,479,501,633]*(size//4) for j,size in enumerate(sizes)]
        peers=[[3431+j]+[89,122,511,635]*(256 if bg=="prefill" or bg=="mixed" and j%2 else 64) for j in range(B)]
        reset_cache(url,mode!="gpu")
        for j,p in enumerate(donors):request(url,p,1,tag+f"-seed{j}")
        request(url,[42,87],1,tag+"-flush")
        if arm in ("restore","split"):reset_cache(url,False)
        if bg!="prefill":
            for j,p in enumerate(peers):
                if bg!="mixed" or not j%2:request(url,p,1,tag+f"-seedP{j}")
        before=counters(url);bar=threading.Barrier(B+1);ready=threading.Event()
        def peer(j):
            bar.wait();return request(url,peers[j],48,tag+f"-peer{j}",ready if j==0 else None)
        with cf.ThreadPoolExecutor(B+len(donors)) as pool:
            online=[pool.submit(peer,j) for j in range(B)];bar.wait()
            if bg!="prefill" and not ready.wait(180):raise TimeoutError(tag)
            if bg=="prefill":time.sleep(.003)
            returned=clock()
            if arm in ("pure_dma","resident_dma"):
                signal("cf-go",dict(tag=tag,times=[returned+4_000_000*j for j in range(len(sizes))]))
            if arm=="split":
                for fut in online:fut.result()
            def donor(j):
                if j:time.sleep((.004 if B<=8 else .006)*j)
                return request(url,donors[j],12,tag+f"-donor{j}")
            fg=[] if arm in ("peer_only","pure_dma") else [pool.submit(donor,j) for j in range(len(donors))]
            records=[f.result() for f in fg];others=[f.result() for f in online]
        after=counters(url)
        if mode=="counterfact":
            request(url,[71,381],1,"CF-check-"+tag)
        data=dict(tag=tag,B=B,L=L,S=S,expected=sum(sizes)*131072,background=bg,arm=arm,mode=mode,rep=rep,returned=returned,
                  donors=records,peers=others,before=before,after=after)
        with (out/"joins.jsonl").open("a") as f:f.write(json.dumps(data,separators=(",",":"))+"\n")

if __name__=="__main__":
    import sys
    from pathlib import Path
    run(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
