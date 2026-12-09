"""Same-input resident and native-restore controls; physical forward equality is audited after execution."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
from threading import Barrier
import time

def inputs(b,length,trial):
    donor=[7310+trial]+[381,479,501,633]*(length//4)
    peers=[[6800+i]+[89,122,511,635]*64 for i in range(b-1)]
    return [donor,*peers]

def input_digest(prompt):
    return hashlib.sha256(json.dumps(prompt,separators=(",",":")).encode()).hexdigest()

def run(url,out,rep):
    from controlled import request,reset_cache,counters
    from admissions import prime_load_counter
    prime_load_counter(url,out)
    shapes=[(1,1024),(1,8192),(2,1024),(8,8192)]
    cases=[(b,length,trial,arm) for b,length in shapes for trial in range(3) for arm in ("resident","restore")]
    random.Random(2607+rep).shuffle(cases)
    for b,length,trial,arm in cases:
        tag=f"J-fixed-{b}-{length}-{trial}-{arm}"
        prompts=inputs(b,length,trial)
        reset_cache(url,True)
        request(url,prompts[0],1,tag+"-seed")
        request(url,[53,81],1,tag+"-flush")
        if arm=="restore":reset_cache(url,False)
        for i,prompt in enumerate(prompts[1:]):request(url,prompt,1,tag+f"-seedP{i}")
        before=counters(url)
        barrier=Barrier(b)
        def timed(slot):
            barrier.wait()
            q=request(url,prompts[slot],8,tag+f"-slot{slot}")
            q["input_sha"]=input_digest(prompts[slot])
            return q
        with ThreadPoolExecutor(b) as pool:results=list(pool.map(timed,range(b)))
        target=length*131072 if arm=="restore" else 0
        deadline=time.monotonic()+3
        key="vllm:kv_offload_load_bytes_total"
        while True:
            after=counters(url)
            if (key in before and key in after and after[key]-before[key]==target) or time.monotonic()>=deadline:break
            time.sleep(.05)
        record=dict(tag=tag,B=b,L=length,S=256,trial=trial,arm=arm,rep=rep,donors=results[:1],peers=results[1:],
                    expected=target,before=before,after=after)
        with (out/"fixed-batches.jsonl").open("a") as f:f.write(json.dumps(record,separators=(",",":"))+"\n")
