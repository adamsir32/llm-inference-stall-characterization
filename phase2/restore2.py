"""Phase-resolved native KV restore and a same-process worker-notice forwarding intervention."""
import argparse,ast,copy,csv,hashlib,json,os,random,subprocess,sys,threading,time
from pathlib import Path
import torch
from vllm import LLM,SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler as Handler
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import OffloadingConnectorWorker
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector
if not hasattr(os,'memfd_create'):
    import ctypes
    libc=ctypes.CDLL(None,use_errno=True)
    def memfd_create(name,flags=1):
        result=libc.memfd_create(os.fsencode(name),ctypes.c_uint(flags))
        if result<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
        return result
    os.memfd_create=memfd_create
clock=time.perf_counter_ns
p=argparse.ArgumentParser();p.add_argument('policy',choices=['native','sync','early','budget']);p.add_argument('block',type=int);p.add_argument('kind',choices=['timing','chain','cupti'])
a=p.parse_args();detail=a.kind!='timing'
private_summary=os.environ.get('P2_PRIVATE_SUMMARY')=='1'
name=f'summaryprivate_{a.policy}_{a.block}' if private_summary else f'restore_{a.policy}_{a.kind}_{a.block}'
out=Path('phase2/raw')/(name+os.environ.get('P2_TRACE_REV',''));out.mkdir(parents=True,exist_ok=True)
active=None;guard_lock=threading.Lock(); original_recv=Scheduler._update_from_kv_xfer_finished;queued=set();delivered=set()
def log(name,rid='',**kw):
    if active is not None and detail:active['events'].append(dict(name=name,rid=str(rid),t=clock(),**kw))
def donor(x):return 'p2donor' in str(x)
orig=Handler.transfer_async
def transfer(self,job,*args,**kw):
    t=clock();ok=orig(self,job,*args,**kw)
    if ok and active is not None and detail and not self.gpu_to_cpu:
        tr=self._transfers[-1]
        # Native start/end events are pooled and can be reused before the wave ends.
        # Place a new immutable, timed completion marker after the copy on its stream.
        marker=torch.Event('cuda',enable_timing=True);marker.record(tr.stream)
        active['loads'].append((job,int(tr.num_bytes),marker));log('submitted',job,bytes=int(tr.num_bytes),before=t)
    return ok
Handler.transfer_async=transfer
poll=Handler.get_finished
def polled(self,*args):
    z=poll(self,*args)
    if detail and active is not None and not self.gpu_to_cpu:
        for res in z:log('polled',res.job_id)
    return z
Handler.get_finished=polled
start_transfers=OffloadingConnectorWorker.start_kv_transfers
def submit_plan(self,metadata,*args,**kw):
    if active is not None and detail:
        for job,entry in metadata.load_jobs.items():
            log('job_owner',entry.req_id,job=int(job),sync=bool(entry.sync))
    return start_transfers(self,metadata,*args,**kw)
OffloadingConnectorWorker.start_kv_transfers=submit_plan
observe=OffloadingConnectorWorker.get_finished
def notice(self,*args,**kw):
    z=observe(self,*args,**kw)
    if active is not None:
        for rid in z[1] or ():
            if donor(rid):
                log('worker_notice',rid)
                if a.policy=='early' and rid not in getattr(self,'_failed_recving',set()):
                    with guard_lock:queued.add(rid)
    return z
OffloadingConnectorWorker.get_finished=notice
def received(self,msg):
    ids=set(msg.finished_recving or ())
    if active is not None:
        for rid in ids:
            if donor(rid):log('normal_receipt',rid)
    if a.policy=='early':
        with guard_lock:
            duplicate=delivered.intersection(ids);delivered.difference_update(duplicate);queued.difference_update(ids)
        if duplicate:msg=copy.copy(msg);msg.finished_recving=ids-duplicate
    return original_recv(self,msg)
Scheduler._update_from_kv_xfer_finished=received
schedule=Scheduler.schedule
def sched(self,*args,**kw):
    if active is not None:
        if a.policy=='early':
            with guard_lock:ready=[r for r in queued if r in self.requests and self.requests[r].status==RequestStatus.WAITING_FOR_REMOTE_KVS]
            if ready:
                original_recv(self,KVConnectorOutput(finished_recving=set(ready)))
                with guard_lock:delivered.update(ready);queued.difference_update(ready)
                for r in ready:log('forwarded_receipt',r)
        if detail:log('schedule_entry',eligible=sorted(r for r in self.finished_recving_kv_req_ids if donor(r)))
    z=schedule(self,*args,**kw)
    if active is not None and detail:
        for r,n in z.num_scheduled_tokens.items():
            if donor(r) and n>0:log('admit',r,n=n)
    return z
Scheduler.schedule=sched
pre=ActiveKVConnector.pre_forward
def pref(self,scheduler_output,*args,**kw):
    z=pre(self,scheduler_output,*args,**kw)
    if detail and active is not None:
        for r,n in scheduler_output.num_scheduled_tokens.items():
            if donor(r) and n>0:
                log('forward_boundary',r);break
    return z
ActiveKVConnector.pre_forward=pref
execute=GPUModelRunner.execute_model
def ex(self,scheduler_output,*args,**kw):
    rs=[str(r) for r,n in scheduler_output.num_scheduled_tokens.items() if donor(r) and n>0] if detail and active is not None else []
    start=clock();res=execute(self,scheduler_output,*args,**kw)
    if rs:log('execute_return',','.join(rs),start=start)
    return res
GPUModelRunner.execute_model=ex
options={'async_scheduling':False} if a.policy=='sync' else {}
if a.policy=='budget':options['kv_transfer_config']={'kv_connector':'OffloadingConnector','kv_role':'kv_both','kv_connector_extra_config':{'sync_load_budget_bytes':2**30}}
llm=LLM(model=os.environ['LLAMA'],dtype='bfloat16',max_model_len=8704,max_num_seqs=20,max_num_batched_tokens=2048,kv_cache_memory_bytes=6*2**30,block_size=16,enable_prefix_caching=True,kv_offloading_size=3.0,kv_offloading_backend='native',disable_log_stats=True,compilation_config={'cudagraph_capture_sizes':[1,2,4,8,12,16,20]},**options)
e=llm.llm_engine
def par(n):return SamplingParams(temperature=0,max_tokens=n,ignore_eos=True,detokenize=False)
def prime(ps):
    llm.generate(ps,par(1),use_tqdm=False);torch.cuda.synchronize()
    while e.has_unfinished_requests():e.step()
def prompt(ids):return {'prompt_token_ids':ids}
def align():
    pairs=[]
    for j in range(8):
        ev=torch.Event('cuda',enable_timing=True);t=clock();ev.record();ev.synchronize();u=clock();pairs.append((u-t,t,u,ev))
    _,lo,hi,ev=min(pairs,key=lambda v:v[0]);return lo,hi,ev
if a.kind=='cupti':
    import ctypes
    # Block 0 retains the legacy activity control. CUDA 13 reports native batched H2D copies.
    default_collector='local/collector.so' if a.block==0 else 'local/collector13.so'
    collector_path=Path(os.environ.get('P2_COLLECTOR',default_collector)).resolve()
    collect=ctypes.CDLL(str(collector_path))
toolcode="import ast,sys;tree=ast.parse(sys.argv[1]);assert sum(isinstance(n,ast.FunctionDef) for n in ast.walk(tree))==1;print('PASS')"
source="def square(x):\n return x*x\n";verdict=llm.get_tokenizer().encode('Python syntax check: PASS. Summarize the code review.',add_special_tokens=False)
settings=[(8,1025,1,4),(8,8193,1,4),(1,1025,1,1),(16,4097,2,12),(8,1025,1,13)]
if a.kind=='cupti':settings=[(8,int(os.environ.get('P2_KV_CTX','1025')),1,4)]
order=[(cfg,arm,r) for cfg in settings for arm in ('resident','restore') for r in range(1 if a.kind!='timing' else 2)]
random.Random(295+a.block).shuffle(order);rows=[]
for (B,L,D,phase),arm,rep in order:
    donors=[prompt([2110+i]+[523,741,915,260]*((L-1)//4)) for i in range(D)]
    peers=[prompt([1400+j,553,681,721]*128) for j in range(B)]
    prime(donors);prime([prompt([13])])
    if arm=='restore':
        for _ in range(12):
            if llm.reset_prefix_cache():break
            prime([prompt([13])])
        else:raise RuntimeError('cannot reset')
    prime(peers);queued.clear();delivered.clear()
    lo,hi,anchor=align();rec=dict(B=B,L=L,D=D,phase=phase,rep=rep,arm=arm,block=a.block,anchor_lo=lo,anchor_hi=hi,events=[],loads=[],pub=[],agent={})
    for i,ps in enumerate(peers):e.add_request('peer'+str(i),ps,par(64))
    added=False;follow=False;seen={};active=rec
    if a.kind=='cupti' and arm=='restore':torch.cuda.synchronize();collect.begin(os.fsencode(str(out)))
    rec['start']=clock()
    while e.has_unfinished_requests() or not added or not follow:
        if not added and len(seen.get('peer0',[]))>=phase:
            rec['arrival']=clock()
            for j,ps in enumerate(donors):e.add_request('p2donor'+str(j),ps,par(8))
            added=True
        if not follow and all(len(seen.get('p2donor'+str(j),[]))==8 for j in range(D)):
            ts=clock();res=subprocess.run([sys.executable,'-I','-S','-c',toolcode,source],capture_output=True,text=True,check=True);assert res.stdout.strip()=='PASS';rec['agent'].update(tool_start=ts,tool_end=clock())
            ids=[1101]+[tok for j in range(D) for tok in seen['p2donor'+str(j)]]+verdict
            summary_prompt=prompt(ids);params=par(16)
            if private_summary:
                summary_prompt['cache_salt']=f'p2-summary-{a.block}-{B}-{L}-{D}-{phase}-{arm}-{rep}'
                params.skip_reading_prefix_cache=True
            e.add_request('summary',summary_prompt,params);follow=True
        for x in e.step():
            t=clock();r=x.request_id;v=list(x.outputs[0].token_ids)
            if private_summary and r=='summary':rec['summary_cached_tokens']=getattr(x,'num_cached_tokens',None)
            if len(v)>len(seen.get(r,[])):seen[r]=v;rec['pub'].append([r,len(v),t])
    rec['end']=clock();active=None
    if a.kind=='cupti' and arm=='restore':torch.cuda.synchronize();collect.finish()
    assert len(seen)==B+D+1 and len(seen['summary'])==16 and all(len(seen['peer'+str(j)])==64 for j in range(B))
    rec['hashes']={r:hashlib.sha256(str(v).encode()).hexdigest() for r,v in seen.items()}
    trs=rec.pop('loads');rec['dma']=[dict(job=int(job),bytes=size,end_ms=anchor.elapsed_time(marker)) for job,size,marker in trs]
    if arm=='restore' and detail:
        assert rec['dma']
        if a.policy!='budget':assert any(ev['name']=='worker_notice' for ev in rec['events'])
    rows.append(rec)
    (out/'waves.json').write_text(json.dumps(rows,separators=(',',':')))
meta={'waves':len(rows),'async':e.vllm_config.scheduler_config.async_scheduling}
if a.kind=='cupti':meta['collector']=collector_path.name
(out/'done.json').write_text(json.dumps(meta))
