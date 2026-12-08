"""Controlled request joins with different lengths, arrival phase, active batch and software path."""
import concurrent.futures as cf
import json
import random
import threading
import time
from controlled import request,reset_cache,counters,clock

def run(url,out,rep,mode):
    shapes=[(1,8192,16,"decode"),(8,16384,128,"decode"),(16,32768,1024,"mixed"),(32,8192,4096,"prefill")]
    arms=["resident","restore","split","peer_only"]
    jobs=[(shape,arm) for shape in shapes for arm in arms]
    random.Random(410+rep).shuffle(jobs)
    for index,((B,L,S,bg),arm) in enumerate(jobs):
        tag=f"J-{B}-{L}-{S}-{arm}"
        donors=[[stamp]+[381,479,501,633]*(size//4) for stamp,size in ((7133,L),(7137,S))]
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
        with cf.ThreadPoolExecutor(B+2) as pool:
            online=[pool.submit(peer,j) for j in range(B)];bar.wait()
            if bg!="prefill" and not ready.wait(180):raise TimeoutError(tag)
            if bg=="prefill":time.sleep(.003)
            returned=clock()
            if arm=="split":
                for fut in online:fut.result()
            def donor(j):
                if j:time.sleep(.004 if B<=8 else .012)
                return request(url,donors[j],12,tag+f"-donor{j}")
            fg=[] if arm=="peer_only" else [pool.submit(donor,j) for j in range(2)]
            records=[f.result() for f in fg];others=[f.result() for f in online]
        after=counters(url)
        data=dict(tag=tag,B=B,L=L,S=S,background=bg,arm=arm,mode=mode,rep=rep,returned=returned,
                  donors=records,peers=others,before=before,after=after)
        with (out/"joins.jsonl").open("a") as f:f.write(json.dumps(data,separators=(",",":"))+"\n")
