"""Repeated fully warmed requests around a 16-token boundary with equal outputs per matched prompt."""
import json
import random
import time
from controlled import request,reset_cache,counters
def run(url,out,rep,mode):
    seeded=mode=="native" and out.parent.name.startswith("alignment-counted-")
    if seeded:
        reset_cache(url,True)
        canary=[631,843,712,463]*128+[535]
        request(url,canary,8,"alignment-baseline-prime")
        request(url,[555,732],1,"alignment-baseline-flush")
        reset_cache(url,False)
        request(url,canary,8,"alignment-baseline-load")
        counter="vllm:kv_offload_load_bytes_total"
        if not counters(url).get(counter):raise RuntimeError("missing initialized load counter")
    rng=random.Random(646+rep)
    lengths=[4095,4096,4097,8191,8192,8193,32767,32768,32769];rng.shuffle(lengths)
    for n in lengths:
        reset_cache(url,mode=="native")
        prompt=([2723,1075,820,41]*(n//4+1))[:n]
        key=f"align-{rep}-{n}"
        prime=request(url,prompt,8,key+"-prime")
        request(url,[411,362],1,key+"-settle")
        time.sleep(.06)
        for i in range(3):
            before=counters(url)
            r=request(url,prompt,8,key+"-"+str(i))
            after=counters(url)
            if seeded and (counter not in before or counter not in after):
                raise RuntimeError("load counter disappeared")
            if prime["tokens"]!=r["tokens"]:raise ValueError("warmed single-request output differs")
            with (out/"alignment.jsonl").open("a") as f:
                f.write(json.dumps(dict(mode=mode,rep=rep,length=n,trial=i,prime_hash=prime["sha"],request=r,before=before,after=after))+"\n")
