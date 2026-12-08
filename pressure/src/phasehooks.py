"""Scope ownership counts to scheduling boundaries. Never count external/token-hit blocks as newly reserved."""
import os
import time
import kvhooks as k

def install():
    original_emit=k.emit
    def small(kind, **v):
        if kind=="alloc":
            v["new_count"]=sum(map(len,v.pop("new_pages")))
        if kind=="release":
            v["released"]=sum(map(len,v.pop("pages")))
            v["cached"]=len(v["cached"])
            v["evictable"]=len(v["evictable"])
        if kind=="batch":
            v["evicted"]=len(v["evicted"])
        original_emit(kind,**v)
    k.emit=small
    target="vllm.v1.core.sched.scheduler"
    base=k.installers[target]
    def observe(module):
        base(module)
        def sample(fn,scheduler,*a,**kw):
            output=fn(scheduler,*a,**kw)
            waiting={}
            state_counts={}
            for rid,req in scheduler.requests.items():
                name=getattr(req.status,"name","")
                state_counts[name]=state_counts.get(name,0)+1
                if name=="WAITING_FOR_REMOTE_KVS":
                    ids=scheduler.kv_cache_manager.get_block_ids(rid)
                    waiting[rid]=sum(map(len,ids))
            state=(len(scheduler.running),len(scheduler.waiting),waiting)
            k.local.remote_pages=sum(waiting.values())
            if waiting or state!=getattr(scheduler,"_pressure_sample",None) or output.num_scheduled_tokens:
                k.emit("pressure",running=state[0],queued=state[1],states=state_counts,remote=waiting,
                       preempted=list(getattr(output,"preempted_req_ids",[]) or []),
                       physical=len(output.num_scheduled_tokens),free=scheduler.kv_cache_manager.block_pool.get_num_free_blocks())
                scheduler._pressure_sample=state
            return output
        k.around(module.Scheduler,"schedule",sample)
    k.installers[target]=observe
    worker_name="vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker"
    worker_base=k.installers[worker_name]
    def store_owners(module):
        worker_base(module)
        def start(fn,self,meta):
            for job,entry in meta.store_jobs.items():
                k.emit("store_job",job=int(job),rid=entry.req_id)
            return fn(self,meta)
        k.around(module.OffloadingConnectorWorker,"start_kv_transfers",start)
    k.installers[worker_name]=store_owners

def byte_cap(installers):
    """Defer before allocation via native queue rotation. Always admit one oversized request alone."""
    import math
    limit=int(os.environ["PRESSURE_RESERVED_LIMIT"])
    scheduler_name="vllm.v1.core.sched.scheduler"
    connector_name="vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler"
    page_name="vllm.v1.core.kv_cache_manager"
    base_pages=installers.get(page_name)
    incremental=os.getenv("PRESSURE_ONLY_NEW")=="1"
    allocated={}
    base_sched=installers.get(scheduler_name)
    base_lookup=installers.get(connector_name)
    def observe_lookup(module):
        if base_lookup:base_lookup(module)
        def lookup(fn,self,req,*args,**kw):
            result=fn(self,req,*args,**kw)
            tokens=(result[0] or 0) if incremental else req.num_prompt_tokens
            k.local.candidate=math.ceil(tokens/16)
            return result
        k.around(module.OffloadingConnectorScheduler,"get_num_new_matched_tokens",lookup)
    def gate(module):
        if base_sched:base_sched(module)
        def admit(fn,self):
            if not fn(self):return False
            reserved=sum((allocated.get(rid,0) if incremental else sum(map(len,self.kv_cache_manager.get_block_ids(rid)))) for rid,req in self.requests.items()
                         if getattr(req.status,"name","")=="WAITING_FOR_REMOTE_KVS")
            return not reserved or (reserved+getattr(k.local,"candidate",0))*2**21<=limit
        k.around(module.Scheduler,"_admits_inflight_kv_load",admit)
    installers[connector_name]=observe_lookup
    installers[scheduler_name]=gate
    if incremental:
        def record(mod):
            if base_pages:base_pages(mod)
            def free(fn,self,req):
                allocated.pop(req.request_id,None);return fn(self,req)
            k.local.new_page_ledger=allocated
            k.around(mod.KVCacheManager,"free",free)
        installers[page_name]=record
