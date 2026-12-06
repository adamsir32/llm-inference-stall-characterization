"""End-to-end real CPU prefix restore into vLLM's GPU KV pool during an online stream."""
import ctypes,csv,hashlib,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from vllm import LLM,SamplingParams
from vllm.config import KVTransferConfig
from vllm.v1.kv_offload.worker.cpu_gpu import CpuGpuOffloadingHandler
from vllm.v1.kv_offload.mediums import CPULoadStoreSpec
M=1024**2
import threading
from vllm.v1.core.sched.scheduler import Scheduler
clock=time.perf_counter_ns
out=Path(os.environ['OUT']);out.mkdir(exist_ok=True,parents=True)
def write(name,rows):
    if not rows:return
    with (out/(name+'.csv')).open('a',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        if not f.tell():wr.writeheader()
        wr.writerows(rows)
def digest(x):return hashlib.sha256(json.dumps(x).encode()).hexdigest()
gated=os.getenv('MATCH_BATCH')=='1'
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnectorWorker
orig_finished=OffloadingConnectorWorker.get_finished
def finish(self,*args):
    sent,recv=orig_finished(self,*args)
    if obs.get('active') and any('donor' in str(x) for x in recv):obs.setdefault('notified',clock())
    if gated and obs.get('active'):
        obs['held'].update(recv)
        if not obs['online_complete']:return sent,set()
        recv=set(obs['held']);obs['held'].clear()
    return sent,recv
OffloadingConnectorWorker.get_finished=finish
orig=CpuGpuOffloadingHandler.transfer_async
obs={'active':False}
fn=ctypes.CDLL('libcudart.so.12').cudaMemcpyAsync
fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_void_p];fn.restype=ctypes.c_int
def transfer(self,job_id,spec):
    if not isinstance(spec[0],CPULoadStoreSpec):
        if os.getenv('FENCE_STORE')=='1':self.d2h_stream.wait_stream(torch.cuda.current_stream())
        return orig(self,job_id,spec)
    if not obs['active']:return orig(self,job_id,spec)
    src,dst=[np.asarray(s.block_ids) for s in spec]
    assert self.block_size_factor==1 and len(src)==len(dst)
    runs=np.split(np.arange(len(src)),np.flatnonzero((np.diff(src)!=1)|(np.diff(dst)!=1))+1)
    stream=self.h2d_stream;a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record(stream);t=clock();size=0
    planes=[(p,q) for h,g,k in zip(self.cpu_tensors,self.gpu_tensors,self.kv_dim_before_num_blocks) for p,q in (zip(h.unbind(0),g.unbind(0)) if k else [(h,g)])]
    for h,g in planes:size+=h[0].numel()*h.element_size()*len(src)
    if obs['method']=='coalesced':
        for h,g in planes:
            stride=h.stride(0)*h.element_size()
            assert h.is_pinned() and stride==g.stride(0)*g.element_size()==h[0].numel()*h.element_size()
            for r in runs:
                i=int(r[0]);assert fn(g.data_ptr()+int(dst[i])*stride,h.data_ptr()+int(src[i])*stride,len(r)*stride,1,stream.cuda_stream)==0
        fin=self.events_pool.pop() if self.events_pool else torch.cuda.Event()
        fin.record(stream);self.transfer_events[job_id]=fin;ok=True
    else:ok=orig(self,job_id,spec)
    b.record(stream);obs['transfers'].append((a,b,(clock()-t)/1e6,size,len(src),len(runs),len(planes),job_id))
    def watch():
        b.synchronize()
        obs['observed']=clock()
    watcher=threading.Thread(target=watch);watcher.start();obs['watchers'].append(watcher)
    return ok
schedule=Scheduler.schedule
def sched(self,*args,**kw):
    v=schedule(self,*args,**kw)
    if obs.get('active') and any('donor' in str(x) for x in v.num_scheduled_tokens):
        obs.setdefault('admitted',clock())
    return v
Scheduler.schedule=sched
CpuGpuOffloadingHandler.transfer_async=transfer
conf=KVTransferConfig(kv_connector='OffloadingConnector',kv_role='kv_both',kv_connector_extra_config={'spec_name':'CPUOffloadingSpec','num_cpu_blocks':2600,'block_size':16})
llm=LLM(model=os.environ['MODEL'],dtype='bfloat16',max_model_len=16512,max_num_seqs=16,max_num_batched_tokens=4096,kv_cache_memory_bytes=12*1024**3,block_size=16,kv_transfer_config=conf,enable_prefix_caching=True,disable_cascade_attn=True,seed=91,generation_config='vllm',disable_log_stats=True)
eng=llm.llm_engine;tok=llm.get_tokenizer()
text='\n'.join(p.read_text(errors='replace') for p in sorted(Path('/usr/share/doc/zlib1g-dev/examples').glob('*.c')))
body=tok.encode(text,add_special_tokens=False)
def pars(n):return SamplingParams(temperature=0,ignore_eos=True,min_tokens=n,max_tokens=n,detokenize=False)
def req(label,n):
    tag=tok.encode('Code review '+str(label)+'\n',add_special_tokens=False)
    return dict(prompt_token_ids=(tag+body*3)[:n])
online=[req('online'+str(i),1025) for i in range(8)]
def prime(prompts):
    ans=llm.generate(prompts,pars(1),use_tqdm=False)
    torch.cuda.synchronize()
    while eng.has_unfinished_requests():eng.step()
    return [list(a.outputs[0].token_ids) for a in ans]
rng=random.Random(85);all_outputs=[]
for rep in range(3):
    cases=[(n,m) for n in (1025,8193) for m in ('resident','native','coalesced')]
    rng.shuffle(cases)
    for n,m in cases:
        donor=req('donor'+str(n),n)
        prime([donor])
        # A short request lets the connector publish asynchronous store completions.
        # This prompt never fills a 16-token KV block and induces no further stores.
        prime([dict(prompt_token_ids=[13])])
        if m!='resident':
            scheduler=eng.engine_core.engine_core.scheduler
            for attempt in range(5):
                if scheduler.reset_prefix_cache():break
                prime([dict(prompt_token_ids=[13])])
            else:raise RuntimeError('GPU prefix reset still blocked by outstanding stores')
        prime(online)
        for i,p in enumerate(online):eng.add_request('on'+str(i),p,pars(36))
        seq={};steps=[];first=0;previous=0;arrival=0;end=0
        obs.clear();obs['watchers']=[]
        obs.update(active=False,method=m,transfers=[],held=set(),online_complete=False)
        k=0;donor_seq=[];added=False
        while eng.has_unfinished_requests() or not added:
            if k==5:
                arrival=clock();obs['active']=True
            if not added and k>=5 and (not gated or m!='resident' or obs['online_complete']):
                eng.add_request('donor',donor,pars(8));added=True
            t=clock();ans=eng.step();done=clock()
            ons=[a for a in ans if a.request_id.startswith('on')]
            if ons:
                assert len(ons)==8
                step=len(ons[0].outputs[0].token_ids)
                steps.append(dict(rep=rep,L=n,method=m,online_step=step,itl_ms=(done-previous)/1e6 if previous else 0,engine_ms=(done-t)/1e6))
                previous=done
                if not first:first=done
                for a in ons:seq[a.request_id]=list(a.outputs[0].token_ids)
                if all(a.finished for a in ons):obs['online_complete']=True
            for a in ans:
                if a.request_id=='donor':
                    assert not gated or (obs['online_complete'] and not ons)
                    donor_seq=list(a.outputs[0].token_ids);end=done
            k+=1
            assert k<10000
        obs['active']=False;torch.cuda.synchronize()
        for watcher in obs['watchers']:watcher.join()
        if m!='resident':
            write('notification',[dict(rep=rep,L=n,method=m,**{k:obs.get(k,0) for k in ('observed','notified','admitted')},arrival=arrival,end=end)])
        total=sum(z[3] for z in obs['transfers'])
        assert (total==0 if m=='resident' else total==(n//16)*2*M),(n,m,total)
        assert len(donor_seq)==8 and all(len(x)==36 for x in seq.values()) and len(seq)==8
        sha=digest([donor_seq,sorted(seq.items())])
        all_outputs.append(dict(rep=rep,L=n,method=m,donor=donor_seq,online=seq))
        with (out/'tokens.jsonl').open('a') as f:f.write(json.dumps(all_outputs[-1])+'\n')
        write('connector_steps',steps)
        write('connector_transfers',[dict(rep=rep,L=n,method=m,device_ms=a.elapsed_time(b),host_submit_ms=h,bytes=size,blocks=count,contiguous_runs=r,planes=p,job_id=j) for a,b,h,size,count,r,p,j in obs['transfers']])
        write('connector_trials',[dict(rep=rep,L=n,method=m,transferred_bytes=total,peak_itl_ms=max(x['itl_ms'] for x in steps),tpot_ms=(previous-first)/35e6,donor_latency_ms=(end-arrival)/1e6,output_sha=sha)])
        print('connector',rep,n,m,total,flush=True)
gold={r['L']:r for r in all_outputs if r['method']=='resident' and r['rep']==0}
checks=[]
for r in all_outputs:
    g=gold[r['L']]
    miss=sum(a!=b for a,b in zip(r['donor'],g['donor']))
    live=sum(a!=b for i,ss in r['online'].items() for a,b in zip(ss,g['online'][i]))
    checks.append(dict(rep=r['rep'],L=r['L'],method=r['method'],donor_token_mismatches=miss,online_token_mismatches=live))
write('correctness',checks)
(out/'done.json').write_text(json.dumps({'correct':all(not (v['donor_token_mismatches'] or v['online_token_mismatches']) for v in checks),'trials':len(checks),'fence_store':os.getenv('FENCE_STORE','0'),'matched_batch':gated}))
