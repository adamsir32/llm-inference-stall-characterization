"""Paired warm/cold logits on the fixed long-trace request, same live engine and model."""
import argparse,json,os
from vllm import LLM,SamplingParams
from agent_workload import load_cases,token_hash
from measure import OUT,write

def main():
    p=argparse.ArgumentParser();p.add_argument("--chunk",type=int,default=4096);a=p.parse_args()
    _,corpus=load_cases();anchor=corpus["trace_0003",0];query=corpus["trace_0003",1]
    llm=LLM(model=os.environ["GDN_MODEL"],dtype="bfloat16",enforce_eager=True,enable_prefix_caching=True,skip_tokenizer_init=True,
        gpu_memory_utilization=.60,max_model_len=97551,max_num_seqs=1,max_num_batched_tokens=a.chunk,limit_mm_per_prompt={"image":0,"video":0},seed=405)
    sp=SamplingParams(temperature=0,max_tokens=1,ignore_eos=True,detokenize=False,logprobs=8)
    def run(ids):return llm.generate([{"prompt_token_ids":ids}],sp,use_tqdm=False)[0]
    rows=[]
    for rep in range(4):
        for mode in (("cold","warm") if rep%2==0 else ("warm","cold")):
            llm.reset_prefix_cache()
            if mode=="warm":run(anchor)
            o=run(query);vals=o.outputs[0].logprobs[0]
            ranks=sorted(vals.items(),key=lambda kv:kv[1].rank)
            rows.append(dict(chunk=a.chunk,rep=rep,mode=mode,cached=o.num_cached_tokens,input_sha=token_hash(query),token=o.outputs[0].token_ids[0],
                top_gap=ranks[0][1].logprob-ranks[1][1].logprob,top8=json.dumps([(int(k),v.logprob) for k,v in ranks])))
    write("numerics.csv",rows)
if __name__=="__main__":main()
