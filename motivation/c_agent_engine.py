"""Actual Weka lengths and prefix-block equality, deterministic token contents, one generated token for TTFT."""
import argparse
import gzip
import hashlib
import json
import os
import random
import time
import numpy as np
from vllm import LLM,SamplingParams
from measure import OUT,write

def main():
    p=argparse.ArgumentParser();p.add_argument("arm",choices=["restart","aligned"])
    a=p.parse_args()
    data=json.loads(gzip.decompress(open("motivation/raw/agent_paths.json.gz","rb").read()))
    cases=[(s["id"],s["requests"][:5]) for s in data[:3]]
    cap=max(r["input"] for _,rs in cases for r in rs)+1
    llm=LLM(model=os.environ["GDN_MODEL"],dtype="bfloat16",enforce_eager=True,enable_prefix_caching=a.arm=="aligned",
       skip_tokenizer_init=True,gpu_memory_utilization=.60,max_model_len=cap,max_num_seqs=1,max_num_batched_tokens=4096,
       limit_mm_per_prompt={"image":0,"video":0},seed=405)
    cache=llm.llm_engine.vllm_config.cache_config
    (OUT/"config.json").write_text(json.dumps(dict(cap=cap,enforce_eager=True,actual_mode=cache.mamba_cache_mode,mamba_block_size=cache.mamba_block_size,block_size=cache.block_size),indent=2))
    sp=SamplingParams(temperature=0,ignore_eos=True,max_tokens=1,detokenize=False)
    def call(ids):
        begin=time.perf_counter_ns()
        out=llm.generate([{"prompt_token_ids":ids}],sp,use_tqdm=False)[0]
        return (time.perf_counter_ns()-begin)/1e6,out.num_cached_tokens,out.outputs[0].token_ids[0]
    corpus={}
    for si,(session,rs) in enumerate(cases):
        prefix={}
        for index,r in enumerate(rs):
            ids=[]
            for node in r["path"]:
                if node not in prefix:
                    prefix[node]=np.random.default_rng(31001+si*1000000+node).integers(100,20000,64).tolist()
                ids.extend(prefix[node])
            tail=r["input"]-len(ids)
            ids.extend(np.random.default_rng(30477+si*2000000+index).integers(20000,30000,tail).tolist())
            corpus[session,index]=ids
    for _ in range(3):call([207]*4096)
    rows=[]
    for rep in range(5):
        order=list(cases);random.Random(954+rep).shuffle(order)
        for session,rs in order:
            llm.reset_prefix_cache()
            for index,r in enumerate(rs):
                ids=corpus[session,index]
                ms,hit,token=call(ids)
                rows.append(dict(arm=a.arm,rep=rep,session=session,request=index,length=len(ids),ms=ms,cached_tokens=hit,output_id=token,
                                 input_sha=hashlib.sha256(np.asarray(ids,dtype="<i4").tobytes()).hexdigest()))
            write("agent.csv",rows)
if __name__=="__main__":main()
