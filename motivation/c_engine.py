"""Native vLLM hybrid serving with real Qwen3.5 weights, same request paths across cache arms."""
import argparse
import hashlib
import json
import os
import random
import time
import torch
from vllm import LLM, SamplingParams
from measure import OUT, write

def main():
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["restart","aligned","replayssm"])
    p.add_argument("--block",type=int,default=0)
    a=p.parse_args()
    args=dict(model=os.environ["GDN_MODEL"],dtype="bfloat16",max_model_len=4096,max_num_seqs=8,
              trust_remote_code=False,skip_tokenizer_init=True,gpu_memory_utilization=.40,
              enable_prefix_caching=a.arm!="restart",seed=405,limit_mm_per_prompt={"image":0,"video":0},
              enforce_eager=True)
    if a.arm=="replayssm":args.update(use_replayssm=True,replayssm_buffer_len=8,mamba_backend="triton")
    llm=LLM(**args)
    cache=llm.llm_engine.vllm_config.cache_config
    (OUT/"config.json").write_text(json.dumps({k:str(getattr(cache,k,None)) for k in ("enable_prefix_caching","mamba_cache_mode","mamba_block_size","block_size","mamba_cache_dtype","mamba_ssm_cache_dtype","num_gpu_blocks","use_replayssm","replayssm_buffer_len")},indent=2))
    assert bool(cache.use_replayssm)==(a.arm=="replayssm")
    rows=[]
    def call(ctx,n):
        start=time.perf_counter_ns()
        out=llm.generate([{"prompt_token_ids":ctx}],SamplingParams(temperature=0,max_tokens=n,detokenize=False,ignore_eos=True),use_tqdm=False)[0]
        ms=(time.perf_counter_ns()-start)/1e6
        ids=out.outputs[0].token_ids
        return ms,out.num_cached_tokens,hashlib.sha256(str(list(ids)).encode()).hexdigest()
    for _ in range(3):call([80]*1024,8)
    for rep in range(9):
        cases=[(512,256,2),(1024,960,4),(2048,1024,4),(2048,1984,2)]
        random.Random(912+a.block*29+rep).shuffle(cases)
        for length,fork,fan in cases:
            llm.reset_prefix_cache()
            rng=random.Random(2927+length+fork)
            seq=lambda n:[rng.randrange(100,15000) for _ in range(n)]
            anchor=seq(length)
            paths=[("anchor",anchor),("multi_turn",anchor+seq(64))]
            for j in range(fan):
                paths.append(("fork_"+str(j),anchor[:fork]+seq(64)))
            paths.append(("rollback",anchor[:max(64,fork-128)]+seq(32)))
            for step,(name,ctx) in enumerate(paths):
                ms,hit,h=call(ctx,8)
                rows.append(dict(arm=a.arm,block=a.block,rep=rep,length=length,fork=fork,fan=fan,step=step,scenario=name,
                                 input_tokens=len(ctx),output_tokens=8,ms=ms,cached_tokens=hit,output_sha=h,
                                 input_sha=hashlib.sha256(str(ctx).encode()).hexdigest()))
        write("engine.csv",rows)
    print("rows",len(rows),flush=True)
if __name__=="__main__":main()
