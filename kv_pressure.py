"""Bound the real GPU KV pool; distinguish allocation CPU cost from recompute and admission."""
import hashlib,json,os,sys,time
from pathlib import Path
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
import torch
from vllm import LLM,SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.worker.block_table import BlockTable
from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher
mib,b=map(int,sys.argv[1:3]);out=Path(f'results/pool_{mib}_{b}');out.mkdir(exist_ok=False)
active=False;events=[];steps=[];tick=0;clock=time.perf_counter_ns
def probe(cls,name):
    fn=getattr(cls,name,None)
    if not fn:return
    def wrapped(self,*args,**kwargs):
        if not active:return fn(self,*args,**kwargs)
        s=clock();v=fn(self,*args,**kwargs);e=clock()
        meta=None
        if name=='schedule':meta=[dict(v.num_scheduled_tokens),len(getattr(v,'preempted_req_ids',[]) or []),len(self.waiting),len(self.running)]
        if name=='dispatch':meta=str(v)[:220]
        events.append([tick,name,s,e,meta]);return v
    setattr(cls,name,wrapped)
for cls,method in [(Scheduler,'schedule'),(KVCacheManager,'allocate_slots'),(BlockTable,'commit_block_table'),(CudagraphDispatcher,'dispatch')]:probe(cls,method)
l=LLM(model=os.environ['LLAMA'],dtype='bfloat16',max_model_len=768,max_num_seqs=8,max_num_batched_tokens=512,kv_cache_memory_bytes=mib*2**20,block_size=16,enable_prefix_caching=False,disable_log_stats=True,compilation_config={'cudagraph_capture_sizes':[1,2,4,8]})
e=l.llm_engine;sch=e.engine_core.engine_core.scheduler;tot=sch.kv_cache_manager.block_pool.num_gpu_blocks
def wave(rep,size):
    global active,tick
    events.clear();active=rep>=0;start=clock();seq={};pub=[]
    for j in range(size):e.add_request(str(j),{'prompt_token_ids':[2000+j]+[500+j,553,472,661]*128},SamplingParams(temperature=0,max_tokens=32,ignore_eos=True))
    tick=0
    while e.has_unfinished_requests():
        v=e.step();t=clock()
        for z in v:
            ids=list(z.outputs[0].token_ids)
            if len(ids)>len(seq.get(z.request_id,[])):pub.append([z.request_id,len(ids),t]);seq[z.request_id]=ids
        tick+=1
        assert tick<1000
    active=False
    assert len(seq)==size and all(len(x)==32 for x in seq.values())
    return dict(rep=rep,B=size,start=start,end=clock(),pub=pub,events=events.copy(),hashes={k:hashlib.sha256(str(v).encode()).hexdigest()[:24] for k,v in seq.items()})
wave(-1,8);rows=[]
for rep in range(3):
    for size in (1,8):
        rows.append(wave(rep,size))
        (out/'pool.json').write_text(json.dumps(rows,separators=(',',':')))
(out/'done.json').write_text(json.dumps(dict(block=b,mib=mib,physical_blocks=tot)))
