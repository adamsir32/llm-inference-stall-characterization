"""Factorial matched decode counters. Background transfers execute in the same worker CUDA context."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess as sp
import sys
import time
from controlled import request,reset_cache
from threading import Barrier

def run(url,out,rep,profile):
    request(url,[884,783,663],4,"F-none-4-1-900-prime")
    request(url,[9,29],1,"warm-drain")
    steps=[("none",4,1),("h2d",16,4),("d2h",16,4),("both",16,4),("d2h",2,1),("d2h",2,8),("d2h",32,1)]
    if profile:steps=steps[:4]
    tools=[int(profile==2)] if profile else [0,1]
    jobs=[(d,frag,depth,b,tool) for d,frag,depth in steps for b in ([8] if profile else [1,16]) for tool in tools]
    if not profile:jobs.extend((d,frag,depth,8,0) for d,frag,depth in steps[:4])
    random.Random(824+rep).shuffle(jobs)
    for group,(d,frag,depth,b,tool) in enumerate(jobs):
        reset_cache(url,True)
        for i in range(b):request(url,[1213+i,612,723,836]*125,1,f"warm-{i}")
        tag=f"F-{d}-{frag}-{depth}-{group}"
        host=None
        if tool:
            host=sp.Popen([sys.executable,str(Path(__file__).with_name("tools_host.py")),str(out/f"tools-{group}.json"),"3","3"])
            time.sleep(.15)
        barrier=Barrier(b)
        def call(i):
            barrier.wait()
            return request(url,[1213+i,612,723,836]*125,64,tag+f"-p{i}")
        with cf.ThreadPoolExecutor(b) as pool:result=list(pool.map(call,range(b)))
        if host and host.wait(timeout=120):raise RuntimeError("host tools failed")
        # A separate idle id flushes the prior wave's completion and data validation.
        request(url,[82,93],1,f"drain-{group}")
        with (out/"foreground.jsonl").open("a") as f:
            f.write(json.dumps(dict(tag=tag,rep=rep,direction=d,frag=frag,depth=depth,B=b,tools=tool,requests=result))+"\n")

if __name__=="__main__":
    run(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
