"""Attempt co-location with cold prefill or mixed traffic; realized batch contents are measured separately."""
import concurrent.futures as cf
import json
import random
import threading
import time
from controlled import clock,counters,request,reset_cache

def run(url,out,rep):
    conditions=[(background,arm) for background in ("prefill","mixed") for arm in ("resident","restore")]
    random.Random(411+rep).shuffle(conditions)
    for background,arm in conditions:
        key=f"composition-{rep}-{background}-{arm}"
        donor=[6821]+[231,430,990,640]*2048
        peers=[[5000+j]+[331,437,641,770]*(128 if background=="mixed" and j<4 else 1024) for j in range(8)]
        reset_cache(url,True)
        request(url,donor,1,key+"-prime")
        request(url,[44,75],1,key+"-drain")
        if arm=="restore":reset_cache(url,False)
        if background=="mixed":
            for j in range(4):request(url,peers[j],1,key+f"-primeP{j}")
        before=counters(url)
        barrier=threading.Barrier(9)
        def peer(j):
            barrier.wait(timeout=30)
            return request(url,peers[j],16,key+f"-peer{j}")
        with cf.ThreadPoolExecutor(9) as pool:
            bg=[pool.submit(peer,j) for j in range(8)]
            barrier.wait(timeout=30)
            time.sleep(.012)
            returned=clock()
            d=request(url,donor,8,key+"-donor0")
            online=[f.result() for f in bg]
        row=dict(key=key,B=8,config=[(8192,0)],background=background,arm=arm,rep=rep,tool_return=returned,
                 donors=[d],peers=online,before=before,after=counters(url),expected=2**30 if arm=="restore" else 0)
        with (out/"controlled.jsonl").open("a") as f:f.write(json.dumps(row,separators=(",",":"))+"\n")
