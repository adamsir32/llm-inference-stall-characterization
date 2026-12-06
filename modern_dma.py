"""Head-of-line vs post-forward injection on a released vLLM worker. Local offline engine only."""
import csv,hashlib,json,os,random,sys,time
from pathlib import Path
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
import torch
from vllm import LLM,SamplingParams
block=int(sys.argv[1]);large=os.environ.get('DMA_4G')=='1';profile=os.environ.get('DMA_PROFILE')=='1'
name=('dma4_profile' if profile else 'dma4') if large else 'modern_dma'
out=Path('results')/f'{name}_{block}';out.mkdir(exist_ok=False)
l=LLM(model=os.environ['LLAMA'],dtype='bfloat16',max_model_len=4200 if large else 1536,max_num_batched_tokens=4096,max_num_seqs=8,gpu_memory_utilization=.63,enable_prefix_caching=True,compilation_config={'cudagraph_capture_sizes':[1,2,4,8]})
def install(worker):
    runner=worker.model_runner
    original=runner.execute_model
    capacity=4096 if os.environ.get('DMA_4G')=='1' else 1024
    src=torch.empty(capacity*2**20,dtype=torch.uint8,pin_memory=True).fill_(59);dst=torch.empty_like(src,device='cuda');stream=torch.cuda.Stream()
    s={'step':0,'arm':'none','size':0,'events':[]}
    def inject():
        with torch.cuda.stream(stream):
            u,v=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            u.record();dst[:s['size']*2**20].copy_(src[:s['size']*2**20],non_blocking=True);v.record();s['events'].append((u,v))
    def execute(*a,**kw):
        s['step']+=1;kick=s['step']==6
        if kick and s['arm']=='before':inject()
        z=original(*a,**kw)
        if kick and s['arm']=='after':inject()
        return z
    runner.execute_model=execute
    worker.stall_control=(s,stream,dst)
    return type(runner).__name__
def reset(worker,arm,size):
    s,stream,dst=worker.stall_control;stream.synchronize();s.update(step=0,arm=arm,size=size,events=[])
def finish(worker):
    s,stream,dst=worker.stall_control;stream.synchronize()
    if s['arm']!='none':assert len(s['events'])==1 and int(dst[0])==59
    return s['step'],[u.elapsed_time(v) for u,v in s['events']]
runner=l.collective_rpc(install);engine=l.llm_engine
prompts=[{'prompt_token_ids':[551+j,345,221,121]*(1024 if large else 256)} for j in range(8)]
def wave(arm,mib,rep):
    l.collective_rpc(reset,args=(arm,mib))
    for j,p in enumerate(prompts):engine.add_request(str(j),p,SamplingParams(max_tokens=24,temperature=0,ignore_eos=True))
    seen={};pub=[];s=time.perf_counter_ns()
    while engine.has_unfinished_requests():
        ans=engine.step();t=time.perf_counter_ns()
        for z in ans:
            v=list(z.outputs[0].token_ids)
            if len(v)>len(seen.get(z.request_id,[])):pub.append([int(z.request_id),len(v),t]);seen[z.request_id]=v
    end=time.perf_counter_ns();stat=l.collective_rpc(finish)[0]
    assert len(seen)==8 and all(len(x)==24 for x in seen.values())
    return dict(rep=rep,arm=arm,mib=mib,start=s,end=end,pub=pub,worker=stat,sha=hashlib.sha256(str(sorted(seen.items())).encode()).hexdigest())
wave('none',0,-1);rows=[]
for rep in range(1 if profile else 4):
    arms=[('none',0),('before',4096),('after',4096)] if large else [('none',0),('before',128),('after',128),('before',1024),('after',1024)]
    random.Random(35+block*31+rep).shuffle(arms)
    for arm,n in arms:
        if profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                row=wave(arm,n,rep)
            prof.export_chrome_trace(f'local/dma4_{arm}.json.gz')
        else:row=wave(arm,n,rep)
        rows.append(row);(out/'trials.json').write_text(json.dumps(rows,separators=(',',':')))
(out/'done.json').write_text(json.dumps(dict(runner=runner,block=block,unique_outputs=len(set(w['sha'] for w in rows)))))
