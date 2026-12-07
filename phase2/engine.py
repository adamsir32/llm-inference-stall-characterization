"""Real token-ID engine waves, optional control-path trace, and a frozen forward-graph probe."""
import argparse, csv, functools, hashlib, json, os, random, sys, threading, time
from pathlib import Path
import torch
from vllm import LLM, SamplingParams

clock=time.perf_counter_ns
p=argparse.ArgumentParser()
for name in ('model','family','mode','kind','out'): p.add_argument('--'+name,required=True)
p.add_argument('--block',type=int,default=0);p.add_argument('--quant');p.add_argument('--one',action='store_true')
p.add_argument('--shapes',default='1x1024,4x1024,8x1024,16x1024,32x1024,4x3968')
p.add_argument('--tokens',type=int,default=128)
a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
events=[]; times=[]; answers=[];fixed=[];step=-1;armed=False;cur=None;graphs={};threads=threading.local()
def dump(name,rs):
    if rs:
        with (out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def schedstat():
    return tuple(map(int,Path('/proc/thread-self/schedstat').read_text().split()[:2]))
def wrap(cls,name,label):
    original=getattr(cls,name,None)
    if original is None:return
    @functools.wraps(original)
    def run(*args,**kwargs):
        if not armed:return original(*args,**kwargs)
        depth=getattr(threads,'depth',0);threads.depth=depth+1
        t=clock();torch.cuda.nvtx.range_push(label)
        try:return original(*args,**kwargs)
        finally:
            torch.cuda.nvtx.range_pop();end=clock();threads.depth=depth
            events.append(dict(step=step,thread=threading.get_native_id(),depth=depth,label=label,start=t,end=end))
    setattr(cls,name,run)
if a.kind in ('hooks','node','graph','cupti'):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.engine.output_processor import OutputProcessor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu import async_utils
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    for cls,names in [(Scheduler,'schedule update_from_output'),(KVCacheManager,'allocate_slots get_computed_blocks free'),(OutputProcessor,'process_outputs'),(GPUModelRunner,'prepare_inputs gather_batch_req_state finish_requests free_states add_requests update_requests execute_model sample_tokens sample postprocess_sampled postprocess_num_computed_tokens'),(CudaGraphManager,'run_fullgraph run_pw_graph')]:
        for name in names.split():wrap(cls,name,cls.__name__+'.'+name)
    for obj in list(vars(async_utils).values()):
        if isinstance(obj,type) and obj.__module__==async_utils.__name__ and 'get_output' in obj.__dict__:wrap(obj,'get_output',obj.__name__+'.get_output')
if a.kind=='cta':
    from cta import install as install_cta
    arm_cta,measure_cta=install_cta(out)
if a.kind=='forward':
    from forward import install
    measure_forward=install(out)
if a.kind=='probe':
    from crossover import install
    arm_probe=install(out)
if a.kind=='fixed':
    original=torch.cuda.CUDAGraph.replay
    def replay(self):
        if armed:
            graphs[id(self)]=self
        return original(self)
    torch.cuda.CUDAGraph.replay=replay
if a.kind=='cupti':
    import ctypes
    collector=ctypes.CDLL(str(Path('local/collector.so').resolve()))
    from topology import enable
    enable(out)
options=dict(model=a.model,dtype='bfloat16',max_model_len=max(int(x.split('x')[1]) for x in a.shapes.split(','))+a.tokens,max_num_seqs=32,max_num_batched_tokens=4096,kv_cache_memory_bytes=8*2**30,enable_prefix_caching=False,disable_log_stats=True)
if a.family=='llama13':options.update(skip_tokenizer_init=True)
if a.quant:options['quantization']=a.quant
if a.mode.startswith('split'):
    options['attention_config']={'flash_attn_max_num_splits_for_cuda_graph':int(a.mode[5:])}
if a.mode=='eager':options['enforce_eager']=True
else:
    cfg={'cudagraph_capture_sizes':[1,4,8,16,32]}
    if a.mode in ('piecewise','full'):cfg['cudagraph_mode']=a.mode.upper()
    options['compilation_config']=cfg
if a.mode=='sync':options['async_scheduling']=False
engine=LLM(**options).llm_engine
(out/'config.json').write_text(json.dumps(dict(family=a.family,mode=a.mode,kind=a.kind,block=a.block,async_scheduling=engine.vllm_config.scheduler_config.async_scheduling,graphs=str(engine.vllm_config.compilation_config.cudagraph_mode),quant=a.quant,torch=torch.__version__)))
def wave(B,L,n,traced,rep):
    global armed,step,cur
    rng=random.Random(791+B+L);seen={};issued=clock();first={};last={};pub=[]
    for i in range(B):
        ids=[rng.randrange(80,3000) for j in range(L)]
        sp=dict(temperature=0,ignore_eos=True,max_tokens=n,detokenize=False)
        if a.mode=='final':
            from vllm.sampling_params import RequestOutputKind
            sp['output_kind']=RequestOutputKind.FINAL_ONLY
        engine.add_request(str(i),{'prompt_token_ids':ids},SamplingParams(**sp))
    step=0
    while engine.has_unfinished_requests():
        armed=traced and 12<=step<24
        if traced and step==18 and a.kind=='forward':measure_forward(B,L)
        if traced and step==18 and a.kind=='probe':arm_probe(B,L)
        if traced and step==18 and a.kind=='cta':arm_cta(B,L)
        if traced and step==12 and a.kind in ('node','graph','ncu'):torch.cuda.cudart().cudaProfilerStart()
        if traced and step==12 and a.kind=='cupti':
            torch.cuda.synchronize();collector.begin(os.fsencode(str(out)))
        if armed and a.kind in ('hooks','node','graph'):
            torch.cuda.nvtx.range_push('P2_step_'+str(step));sc=schedstat()
        t=clock();res=engine.step();end=clock()
        if armed and a.kind in ('hooks','node','graph'):
            th=schedstat();torch.cuda.nvtx.range_pop()
            events.append(dict(step=step,thread=threading.get_native_id(),depth=-1,label='engine.step',start=t,end=end))
        else:sc=th=(0,0)
        if traced and ((step==23 and a.kind in ('node','graph')) or (step==12 and a.kind=='ncu')):torch.cuda.cudart().cudaProfilerStop()
        if traced and step==23 and a.kind=='cupti':
            torch.cuda.synchronize();collector.finish()
        for r in res:
            rid=r.request_id;ids=list(r.outputs[0].token_ids)
            if len(ids)>len(seen.get(rid,())):first.setdefault(rid,end);last[rid]=end;seen[rid]=ids;pub.append((rid,len(ids),end))
        if traced:times.append(dict(B=B,L=L,rep=rep,step=step,start=t,end=end,run_ns=th[0]-sc[0],runqueue_ns=th[1]-sc[1],outputs=len(res)))
        armed=False;step+=1
    finish=clock()
    assert len(seen)==B and all(len(x)==n for x in seen.values()),[(r,len(x)) for r,x in seen.items()]
    if traced:
        for rid,ids in seen.items():
            answers.append(dict(B=B,L=L,rep=rep,rid=rid,start=issued,first=first[rid],last=last[rid],end=finish,tokens=n,sha=hashlib.sha256(bytes(str(ids),'ascii')).hexdigest(),pub=json.dumps([(k,t) for r,k,t in pub if r==rid],separators=(',',':'))))
        dump('steps',times);dump('requests',answers);dump('hooks',events)
shapes=[tuple(map(int,x.split('x'))) for x in a.shapes.split(',')];random.Random(a.block+43).shuffle(shapes)
for b,l in shapes:
    wave(b,l,8,False,-1)
    for rep in range(1 if a.one or a.kind!='normal' else 2):
        wave(b,l,a.tokens,True,rep)
    if a.kind=='cta':measure_cta(b,l)
    if a.kind=='probe' and not (out/'crossover.csv').exists():raise RuntimeError('no matching live decode replay')
    if a.kind=='forward' and not (out/'forward.csv').exists():raise RuntimeError('live forward hook missed')
    if a.kind=='fixed':
        # The model's real stored graph, replayed with frozen inputs; no request advances.
        for idx,g in enumerate(graphs.values()):
            for r in range(12):
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record();g.replay();end.record();end.synchronize()
                fixed.append(dict(B=b,L=l,graph=idx,rep=r,ms=start.elapsed_time(end)))
        dump('frozen',fixed);graphs.clear()
(out/'done.json').write_text(json.dumps(dict(shapes=shapes,rows=len(answers))))
