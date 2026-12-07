"""SGLang's actual prefix cache, full-precision and compressed recurrent checkpoints."""
import argparse,csv,json,os,random,time
from pathlib import Path
from agent_workload import load_cases,token_hash

def main():
    import sglang as sg
    p=argparse.ArgumentParser();p.add_argument("arm",choices=["restart","unified","int8"])
    p.add_argument("--state-slots",type=int,default=0)
    a=p.parse_args();cases,corpus=load_cases()
    out=Path(os.environ["OUT"]);cap=max(map(len,corpus.values()))+128
    kwargs=dict(model_path=os.environ["GDN_MODEL"],dtype="bfloat16",tp_size=1,context_length=cap,mem_fraction_static=.60,
                max_running_requests=4,chunked_prefill_size=4096,disable_cuda_graph=True,disable_radix_cache=a.arm=="restart",
                skip_tokenizer_init=True,disable_custom_all_reduce=True,log_level="info",mamba_ssm_dtype="float32")
    if a.arm=="int8":kwargs["enable_int8_mamba_checkpoint"]=True
    if a.state_slots:kwargs["max_mamba_cache_size"]=a.state_slots
    label="sg_"+a.arm+(f"_s{a.state_slots}" if a.state_slots else "")
    engine=sg.Engine(**kwargs)
    rows=[]
    try:
        (out/"config.json").write_text(json.dumps({**kwargs,"model_path":"Qwen3.5-0.8B","sglang":sg.__version__},indent=2))
        def call(ids):
            t=time.perf_counter_ns()
            res=engine.generate(input_ids=ids,sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True))
            ms=(time.perf_counter_ns()-t)/1e6
            return ms,res["meta_info"].get("cached_tokens"),res["output_ids"][0]
        for _ in range(3):call([207]*4096)
        for rep in range(5):
            order=list(cases);random.Random(954+rep).shuffle(order)
            for session,rs in order:
                engine.flush_cache()
                for i in range(len(rs)):
                    ids=corpus[session,i]
                    ms,hit,y=call(ids)
                    rows.append(dict(arm=label,rep=rep,session=session,request=i,length=len(ids),ms=ms,cached_tokens=hit,output_id=y,input_sha=token_hash(ids)))
                with (out/"agent.csv").open("w",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    finally:engine.shutdown()
if __name__=="__main__":main()
