"""Matched admissions on shared HTTP service, with and without GPU-prefix reset."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import random
import threading
import time
import requests

clock=time.monotonic_ns
def request(url,prompt,n,tag,gate=None):
    arr=clock()
    tokens=[]
    publications=[]
    with requests.post(url+"/v1/completions",headers={"X-Request-Id":tag},
            json=dict(model="llama-3.1-8b-base",prompt=prompt,max_tokens=n,temperature=0,
                      ignore_eos=True,stream=True,return_token_ids=True),stream=True,timeout=180) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b"data: ") or line.endswith(b"[DONE]"):continue
            for choice in json.loads(line[6:]).get("choices",[]):
                ids=choice.get("token_ids") or []
                if ids:
                    tokens.extend(ids)
                    publications.append((len(tokens),clock()))
                    if gate and len(tokens)>=4:gate.set()
    if len(tokens)!=n:raise ValueError((tag,len(tokens),n))
    return dict(id=tag,arr=arr,end=clock(),pub=publications,tokens=tokens,
                sha=hashlib.sha256(str(tokens).encode()).hexdigest())

def counters(url):
    r=requests.get(url+"/metrics",timeout=15);r.raise_for_status()
    result={}
    for line in r.text.splitlines():
        key=line.split("{")[0]
        if key not in ("vllm:kv_offload_load_bytes_total","vllm:external_prefix_cache_hits_total",
                       "vllm:kv_offload_store_bytes_total"):continue
        result[key]=result.get(key,0)+float(line.rsplit(" ",1)[1])
    return result

def reset_cache(url,external):
    for attempt in range(40):
        response=requests.post(url+"/reset_prefix_cache",params={"reset_external":str(external).lower()},timeout=30)
        response.raise_for_status()
        if response.json().get("success") is True:return
        # A short uncached request advances deferred connector completions.
        request(url,[111+attempt],1,f"reset-drain-{clock()}")
        time.sleep(.025)
    raise RuntimeError("prefix reset still has referenced blocks")

def run(url,out,rep,extended=False):
    # Bytes per full token are 128 KiB in the target BF16 32-layer dense model.
    settings=[(1,[(1024,0)]),(8,[(1024,0)]),(8,[(8192,0)]),(8,[(4096,0)]*2),
              (8,[(8192,0),(1024,.004)])]
    if extended:
        settings += [(16,[(2048,0)]*4),(32,[(1024,0)]*8),(8,[(16384,0)]),(8,[(32768,0)])]
    rng=random.Random(808+rep)
    rng.shuffle(settings)
    for group,(B,config) in enumerate(settings):
        peers=[[1500+j,555,777,999]*128+[917] for j in range(B)]
        donors=[[3001+j]+([421,571,613,733]*(L//4)) for j,(L,delay) in enumerate(config)]
        arms=["resident","restore","decode_only"]
        rng.shuffle(arms)
        for arm in arms:
            key=f"c{rep}-{group}-{arm}"
            # Start each arm with identical GPU and external cache reset.
            reset_cache(url,True)
            for j,p in enumerate(donors):request(url,p,1,key+f"-primeD{j}")
            request(url,[83,91],1,key+"-flush")
            if arm=="restore":reset_cache(url,False)
            for j,p in enumerate(peers):request(url,p,1,key+f"-primeP{j}")
            before=counters(url)
            gate=threading.Event()
            def donor(j):
                time.sleep(config[j][1])
                return request(url,donors[j],8,key+f"-donor{j}")
            with cf.ThreadPoolExecutor(B+len(config)) as pool:
                bg=[pool.submit(request,url,p,40,key+f"-peer{j}",gate if j==0 else None) for j,p in enumerate(peers)]
                if not gate.wait(90):raise TimeoutError(key)
                tool_return=clock()
                fg=[] if arm=="decode_only" else [pool.submit(donor,j) for j in range(len(config))]
                loads=[v.result() for v in fg]
                online=[v.result() for v in bg]
            after=counters(url)
            row=dict(key=key,B=B,config=config,arm=arm,rep=rep,tool_return=tool_return,donors=loads,peers=online,
                     before=before,after=after,expected=sum((len(p)-1)*131072 for p in donors) if arm=="restore" else 0)
            with (out/"controlled.jsonl").open("a") as f:f.write(json.dumps(row,separators=(",",":"))+"\n")
