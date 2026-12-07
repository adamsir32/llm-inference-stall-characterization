"""Qwen2.5 full-model vLLM service waves on identical deterministic prompts."""
import argparse,hashlib,json,os,random,time
import torch
from vllm import LLM,SamplingParams
from measure import write,OUT

def main():
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["bf16","fp8_default","fp8_fusion_off","fp8_fusion_on"])
    a=p.parse_args()
    compilation={"cudagraph_capture_sizes":[1,8,16]}
    if a.arm in ("fp8_fusion_off","fp8_fusion_on"):
        flag=a.arm.endswith("_on")
        compilation["pass_config"]={"fuse_norm_quant":flag,"fuse_act_quant":flag}
    kwargs=dict(model=os.environ["MODEL"],dtype="bfloat16",max_model_len=2048,max_num_seqs=16,
          gpu_memory_utilization=.40,enable_prefix_caching=False,skip_tokenizer_init=True,compilation_config=compilation)
    if a.arm!="bf16":kwargs["quantization"]="fp8"
    engine=LLM(**kwargs).llm_engine
    config=engine.vllm_config
    (OUT/"config.json").write_text(json.dumps(dict(arm=a.arm,quant=config.model_config.quantization,
        graphs=str(config.compilation_config.cudagraph_mode),passes=str(config.compilation_config.pass_config),engine=str(config.model_config.architecture)),indent=2))
    def wave(b,l,n):
        rng=random.Random(750+10*b+l)
        start=time.perf_counter_ns()
        for i in range(b):
            engine.add_request(str(i),{"prompt_token_ids":[rng.randrange(64,6000) for _ in range(l)]},SamplingParams(temperature=0,max_tokens=n,ignore_eos=True,detokenize=False))
        first={};last={};ids={}
        while engine.has_unfinished_requests():
            outputs=engine.step();now=time.perf_counter_ns()
            for o in outputs:
                t=o.outputs[0].token_ids
                if len(t)>len(ids.get(o.request_id,[])):
                    first.setdefault(o.request_id,now);last[o.request_id]=now;ids[o.request_id]=list(t)
        end=time.perf_counter_ns()
        assert len(ids)==b and all(len(x)==n for x in ids.values())
        import statistics as st
        return dict(wave_ms=(end-start)/1e6,ttft_ms=st.median((x-start)/1e6 for x in first.values()),tpot_ms=st.median((last[k]-first[k])/1e6/(n-1) for k in ids),
                    output_sha=hashlib.sha256(json.dumps(ids,sort_keys=True).encode()).hexdigest())
    shapes=[(1,128),(1,1024),(8,128),(8,1024)]
    for b,l in shapes:
        for _ in range(3):wave(b,l,8)
    rows=[]
    for rep in range(12):
        random.Random(411+rep).shuffle(shapes)
        for b,l in shapes:rows.append(dict(arm=a.arm,rep=rep,batch=b,length=l,**wave(b,l,32)))
        write("engine.csv",rows)
if __name__=="__main__":main()
