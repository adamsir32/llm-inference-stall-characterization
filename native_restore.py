"""Observe the released vLLM 0.34 native offload handler and earliest scheduled donor step."""
import hashlib,json,os,random,sys,threading,time
from pathlib import Path
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
import torch
from vllm import LLM,SamplingParams
from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler as Handler
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import OffloadingConnectorWorker
from vllm.v1.core.sched.scheduler import Scheduler
# This Python distribution omits the Linux wrapper. Use the same libc call before initialization.
if not hasattr(os,'memfd_create'):
    import ctypes
    libc=ctypes.CDLL(None,use_errno=True)
    create=libc.memfd_create
    create.argtypes=[ctypes.c_char_p,ctypes.c_uint]
    create.restype=ctypes.c_int
    def memfd_create(name,flags=1):
        fd=create(os.fsencode(name),flags)
        if fd<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
        return fd
    os.memfd_create=memfd_create
block=int(sys.argv[1]);policy=os.environ.get('RESTORE_POLICY','default')
tag={'default':'native_ready','sync':'native_sync','check':'native_check'}[policy]
out=Path(f'results/{tag}_{block}');out.mkdir(exist_ok=False);clock=time.perf_counter_ns
state=None
orig=Handler.transfer_async
def transfer(self,job,*args,**kw):
    s=clock();ok=orig(self,job,*args,**kw);e=clock();st=state
    if ok and st is not None and not self.gpu_to_cpu:
        tr=self._transfers[-1]
        row=dict(job=int(job),size=int(tr.num_bytes),submit=s,returned=e)
        st['loads'].append(row)
        def observe():
            tr.end_event.synchronize();row['observed']=clock()
        th=threading.Thread(target=observe);th.start();st['threads'].append(th)
    return ok
Handler.transfer_async=transfer
old=OffloadingConnectorWorker.get_finished
def finished(self,*args,**kwargs):
    z=old(self,*args,**kwargs)
    if state is not None and any('donor' in str(r) for r in (z[1] or set())):state['notices'].append(clock())
    return z
OffloadingConnectorWorker.get_finished=finished
schedule=Scheduler.schedule
def scheduled(self,*args,**kw):
    z=schedule(self,*args,**kw)
    if state is not None and any('donor' in str(r) for r in z.num_scheduled_tokens):state['admissions'].append(clock())
    return z
Scheduler.schedule=scheduled
options={'async_scheduling':False} if policy=='sync' else {}
l=LLM(model=os.environ['LLAMA'],dtype='bfloat16',max_model_len=8704,max_num_seqs=12,max_num_batched_tokens=2048,kv_cache_memory_bytes=6*2**30,block_size=16,enable_prefix_caching=True,kv_offloading_size=3.0,kv_offloading_backend='native',disable_log_stats=True,compilation_config={'cudagraph_capture_sizes':[1,2,4,8,12]},**options)
e=l.llm_engine
def params(k):return SamplingParams(temperature=0,ignore_eos=True,max_tokens=k)
online=[{'prompt_token_ids':[1400+j,553,681,721]*128} for j in range(8)]
def prime(ps):
    l.generate(ps,params(1),use_tqdm=False);torch.cuda.synchronize()
    while e.has_unfinished_requests():e.step()
rows=[]
for rep in range(3):
    order=[(k,m) for k in (1025,8193) for m in ('restore','resident')];random.Random(block*9+rep+120).shuffle(order)
    for length,mode in order:
        donor={'prompt_token_ids':[2110]+[523,741,915,260]*((length-1)//4)}
        prime([donor]);prime([{'prompt_token_ids':[13]}])
        if mode=='restore':
            for i in range(8):
                if l.reset_prefix_cache():break
                prime([{'prompt_token_ids':[13]}])
            else:raise RuntimeError('prefix reset blocked')
        prime(online)
        for j,p in enumerate(online):e.add_request('online'+str(j),p,params(24))
        st=dict(loads=[],notices=[],admissions=[],threads=[],step_bounds=[]);seen={};pub=[];added=False
        while e.has_unfinished_requests() or not added:
            if not added and len(seen.get('online0',[]))>=4:
                state=st;st['arrival']=clock();e.add_request('donor',donor,params(8));added=True
            ts=clock();z=e.step();t=clock();st['step_bounds'].append((ts,t))
            for x in z:
                v=list(x.outputs[0].token_ids)
                if len(v)>len(seen.get(x.request_id,[])):pub.append([x.request_id,len(v),t]);seen[x.request_id]=v
        state=None
        for th in st.pop('threads'):th.join()
        assert len(seen)==9 and len(seen['donor'])==8 and all(len(seen['online'+str(j)])==24 for j in range(8))
        rows.append(dict(block=block,rep=rep,L=length,arm=mode,**st,pub=pub,hashes={k:hashlib.sha256(str(v).encode()).hexdigest()[:24] for k,v in seen.items()}))
        (out/'native.json').write_text(json.dumps(rows,separators=(',',':')))
(out/'done.json').write_text(json.dumps({'block':block,'waves':len(rows),'async_scheduling':e.vllm_config.scheduler_config.async_scheduling}))
