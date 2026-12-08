"""Observers for the installed vLLM 0.34.0. CLOCK_MONOTONIC is shared by Linux processes."""
import functools
import json
import os
import threading
import time

clock = time.monotonic_ns
thread_clock = time.thread_time_ns
sink = None
owner = None
local = threading.local()
evicted = []

def emit(kind, **fields):
    global sink, owner
    pid = os.getpid()
    if sink is None or pid != owner:
        owner = pid
        sink = open(os.path.join(os.environ["KV_EVENT_DIR"], f"engine-{pid}.jsonl"), "a", buffering=1)
    sink.write(json.dumps(dict(kind=kind, t=clock(), **fields), separators=(",", ":")) + "\n")

def around(cls, name, observer):
    original = getattr(cls, name)
    @functools.wraps(original)
    def wrapped(self, *args, **kw):
        return observer(original, self, *args, **kw)
    setattr(cls, name, wrapped)

def timed(fn, *args, **kw):
    start, cpu = clock(), thread_clock()
    value = fn(*args, **kw)
    return value, dict(start=start, end=clock(), thread_ns=thread_clock()-cpu)

def handler(module):
    cls = module.SingleDirectionOffloadingHandler
    def init(fn, self, *a, **kw):
        fn(self, *a, **kw)
        swap = self._swap_blocks_batch
        def submit(src, dst, sizes, **kwargs):
            # Read descriptor sizes after submission. Host arrays belong to this job.
            result, timing = timed(swap, src, dst, sizes, **kwargs)
            import numpy as np
            values, counts = np.unique(sizes.numpy(), return_counts=True)
            if os.getenv("KV_VERIFY_BYTES") and not self.gpu_to_cpu and getattr(self,"_checks",0)<12:
                indexes=np.linspace(0,len(sizes)-1,min(len(sizes),12),dtype=int)
                local.sample=[(int(src[i]),int(dst[i]),int(sizes[i])) for i in indexes]
            emit("submit", job=local.job, h2d=not self.gpu_to_cpu,
                 operation=getattr(swap, "__name__", str(type(swap))),
                 sizes=dict(zip(map(int, values), map(int, counts))), **timing)
            return result
        self._swap_blocks_batch = submit
    def transfer(fn, self, job_id, device_ptrs, cpu_spec):
        local.job = int(job_id)
        local.sample=[]
        result, timing = timed(fn, self, job_id, device_ptrs, cpu_spec)
        emit("transfer", job=int(job_id), h2d=not self.gpu_to_cpu,
             gpu_blocks=sum(map(int,device_ptrs.group_block_counts)), cpu_chunks=len(cpu_spec.block_ids),
             ok=bool(result), **timing)
        if local.sample:
            import ctypes
            import hashlib
            self._transfers[-1].end_event.synchronize()
            copy=ctypes.CDLL("libcuda.so.1").cuMemcpyDtoH_v2
            copy.argtypes=[ctypes.c_void_p,ctypes.c_uint64,ctypes.c_size_t]
            left,right=hashlib.sha256(),hashlib.sha256()
            checked=0
            for host,device,size in local.sample:
                width=min(128,size)
                for offset in sorted({0,(size-width)//2,size-width}):
                    buf=ctypes.create_string_buffer(width)
                    rc=copy(buf,device+offset,width)
                    if rc:raise RuntimeError(f"verification CUDA error {rc}")
                    left.update(ctypes.string_at(host+offset,width));right.update(buf.raw)
                    checked+=width
            emit("verify",job=int(job_id),bytes=checked,host=left.hexdigest(),device=right.hexdigest())
            if left.digest()!=right.digest():raise RuntimeError("restored KV byte mismatch")
            self._checks=getattr(self,"_checks",0)+1
        return result
    def fill(fn, self, *a, **kw):
        result, timing = timed(fn, self, *a, **kw)
        emit("list", job=local.job, layout_method=fn.__name__, **timing)
        return result
    def finished(fn, self, *a, **kw):
        result = fn(self, *a, **kw)
        for r in result:
            emit("event_polled", job=int(r.job_id), ok=r.success, byte_count=r.transfer_size,
                 device_s=r.transfer_time)
        return result
    around(cls, "__init__", init)
    around(cls, "transfer_async", transfer)
    around(cls, "_fill_direct_ops", fill)
    around(cls, "_fill_canonical_ops", fill)
    around(cls, "get_finished", finished)

def worker(module):
    profiler = None
    remaining = None
    def start(fn, self, meta):
        nonlocal profiler, remaining
        # Rep 0's shuffled group 5 is the single 8192-token donor with eight peers.
        target = os.getenv("KV_CUPTI_TARGET", "c0-5-restore-donor0")
        if os.getenv("KV_CUPTI") and remaining is None and any(target in entry.req_id for entry in meta.load_jobs.values()):
            import ctypes
            from pathlib import Path
            folder=Path(os.environ["KV_EVENT_DIR"])/("cupti-"+str(os.getpid()))
            folder.mkdir(exist_ok=False)
            profiler=ctypes.CDLL(os.environ["KV_CUPTI"])
            import torch
            torch.cuda.synchronize()
            profiler.begin(os.fsencode(folder))
            remaining=12
            emit("cupti_start")
        elif remaining is not None and remaining>0:
            remaining-=1
            if remaining==0:
                import torch
                torch.cuda.synchronize()
                profiler.finish()
                emit("cupti_end")
        for job, entry in meta.load_jobs.items():
            emit("load_job", job=int(job), rid=entry.req_id, sync=entry.sync)
        return fn(self, meta)
    def done(fn, self, *a, **kw):
        result = fn(self, *a, **kw)
        for rid in result[1] or ():
            emit("worker_notice", rid=rid)
        return result
    around(module.OffloadingConnectorWorker, "start_kv_transfers", start)
    around(module.OffloadingConnectorWorker, "get_finished", done)

def connector(module):
    def lookup(fn, self, request, num_computed_tokens, *a, **kw):
        result, timing = timed(fn,self,request,num_computed_tokens,*a,**kw)
        emit("lookup", rid=request.request_id, local_tokens=num_computed_tokens,
             external_tokens=result[0], asynchronous=result[1], **timing)
        return result
    def update(fn,self,connector_output):
        for rid in getattr(connector_output,"finished_recving",None) or ():
            emit("scheduler_notice",rid=rid)
        return fn(self,connector_output)
    around(module.OffloadingConnectorScheduler,"get_num_new_matched_tokens",lookup)
    around(module.OffloadingConnectorScheduler,"update_connector_output",update)

def pages(module):
    def alloc(fn,self,request,*a,**kw):
        result,timing = timed(fn,self,request,*a,**kw)
        if result is not None and any(result.blocks):
            emit("alloc",rid=request.request_id,new_pages=result.get_block_ids(),**timing)
        return result
    def free(fn,self,request):
        ids=self.get_block_ids(request.request_id)
        pages=[p for group in ids for p in group]
        result=fn(self,request)
        pool=self.block_pool.blocks
        cached=[p for p in pages if not pool[p].is_null and pool[p].block_hash is not None]
        emit("release",rid=request.request_id,pages=ids,cached=cached,
             evictable=[p for p in cached if pool[p].ref_cnt==0])
        return result
    def lookup(fn,self,request,*a,**kw):
        result=fn(self,request,*a,**kw)
        emit("gpu_hit",rid=request.request_id,tokens=int(result[1]),prompt=int(request.num_prompt_tokens))
        return result
    around(module.KVCacheManager,"allocate_slots",alloc)
    around(module.KVCacheManager,"free",free)
    around(module.KVCacheManager,"get_computed_blocks",lookup)

def pool(module):
    def evict(fn,self,block):
        result=fn(self,block)
        if result: evicted.append(block.block_id)
        return result
    around(module.BlockPool,"_maybe_evict_cached_block",evict)

def scheduler(module):
    def arrival(fn,self,request):
        emit("engine_arrival",rid=request.request_id,prompt=int(request.num_prompt_tokens))
        return fn(self,request)
    def cursor(fn,self,scheduler_output):
        prefill={};decode={}
        for rid,n in scheduler_output.num_scheduled_tokens.items():
            req=self.requests[rid]
            p=min(n,max(0,req.num_prompt_tokens-req.num_computed_tokens))
            if p:prefill[rid]=int(p)
            if n>p:decode[rid]=int(n-p)
        if prefill or decode:emit("batch_composition",prefill=prefill,decode=decode)
        return fn(self,scheduler_output)
    def schedule(fn,self,*a,**kw):
        result,timing=timed(fn,self,*a,**kw)
        if result.num_scheduled_tokens or evicted:
            pool=self.kv_cache_manager.block_pool
            emit("batch",tokens=result.num_scheduled_tokens,free=pool.get_num_free_blocks(),
                 capacity=pool.num_gpu_blocks,evicted=list(evicted),**timing)
            evicted.clear()
        return result
    around(module.Scheduler,"schedule",schedule)
    around(module.Scheduler,"add_request",arrival)
    around(module.Scheduler,"_update_after_schedule",cursor)

def cpu(module):
    cls=module.CPUOffloadingManager
    # Observe physical allocation including evictable, cache-valid chunks.
    def sample(fn,self,*a,**kw):
        result=fn(self,*a,**kw)
        state=(self._num_chunks-self._get_num_free_chunks(),self._num_evictable_cache_chunks,self._num_chunks)
        if getattr(self,"_last_lifecycle_state",None)!=state:
            self._last_lifecycle_state=state
            emit("cpu_pool",used=state[0],evictable=state[1],capacity=state[2])
        return result
    for name in ("prepare_store","complete_store","prepare_load","complete_load"):
        if hasattr(cls,name):
            around(cls,name,sample)

def runner(module):
    def execute(fn,self,scheduler_output,*a,**kw):
        result,timing=timed(fn,self,scheduler_output,*a,**kw)
        if scheduler_output.num_scheduled_tokens:
            emit("execute",rids=list(scheduler_output.num_scheduled_tokens),**timing)
        return result
    around(module.GPUModelRunner,"execute_model",execute)

installers={
    "vllm.v1.kv_offload.cpu.gpu_worker":handler,
    "vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker":worker,
    "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler":connector,
    "vllm.v1.core.kv_cache_manager":pages,
    "vllm.v1.core.block_pool":pool,
    "vllm.v1.core.sched.scheduler":scheduler,
    "vllm.v1.kv_offload.cpu.manager":cpu,
    "vllm.v1.worker.gpu.model_runner":runner,
}
