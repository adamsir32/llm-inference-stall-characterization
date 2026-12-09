"""Relate an evicted immutable prefix hash to a later external lookup. Count each lookup event separately."""
from collections import OrderedDict, Counter
import os
import time
import kvhooks as k

def install(installers):
    timestamp_evictions=bool(os.getenv("PRESSURE_REUSE_EVICTIONS"))
    evicted=OrderedDict()
    pending={}
    identities={}
    def wrap(name,attach):
        previous=installers.get(name)
        def apply(mod):
            if previous:previous(mod)
            attach(mod)
        installers[name]=apply
    def pages(mod):
        def alloc(fn,self,req,*a,**kw):
            prior_owner=getattr(k.local,"alloc_rid",None)
            prior_async=getattr(k.local,"async_alloc",False)
            k.local.alloc_rid=req.request_id
            # On the installed vLLM signature these follow num_lookahead_tokens.
            external=kw.get("num_external_computed_tokens",a[4] if len(a)>4 else 0)
            delayed=kw.get("delay_cache_blocks",a[5] if len(a)>5 else False)
            k.local.async_alloc=bool(delayed and external>0)
            try:return fn(self,req,*a,**kw)
            finally:k.local.alloc_rid,k.local.async_alloc=prior_owner,prior_async
        k.around(mod.KVCacheManager,"allocate_slots",alloc)
    def pool(mod):
        def evict(fn,self,block):
            h=block.block_hash
            ret=fn(self,block)
            if ret and h:
                key=bytes(h[:-4])
                owner=getattr(k.local,"alloc_rid",None)
                evicted[key]=(time.monotonic_ns(),owner,bool(pending.get(owner)),getattr(k.local,"remote_pages",0),
                              getattr(k.local,"async_alloc",False))
                evicted.move_to_end(key)
                if len(evicted)>262144:evicted.popitem(last=False)
            return ret
        k.around(mod.BlockPool,"_maybe_evict_cached_block",evict)
    def conn(mod):
        def lookup(fn,self,req,num_computed_tokens,*a,**kw):
            begin=time.monotonic_ns() if timestamp_evictions else None
            value=fn(self,req,num_computed_tokens,*a,**kw)
            end=time.monotonic_ns() if timestamp_evictions else None
            ext,async_=value;pending[req.request_id]=bool(async_ and ext)
            if ext and ext>0:
                keys=req.block_hashes[num_computed_tokens//16:(num_computed_tokens+ext)//16]
                matched=[evicted[h] for h in keys if h in evicted]
                byowner=Counter((rid,remote,held>0) for _,rid,remote,held,_ in matched)
                async_owners=Counter(owner for _,owner,_,_,async_alloc in matched if async_alloc and owner is not None)
                timing={}
                if timestamp_evictions:
                    width=5_000_000
                    bins=Counter(row[0]//width for row in matched)
                    timing=dict(lookup_start=begin,lookup_end=end,bin_ns=width,eviction_time_bins=sorted(bins.items()))
                k.emit("revisit",rid=req.request_id,remote_tokens=ext,checked=len(keys),matched=len(matched),
                       source=[[r,rm,held,n] for (r,rm,held),n in byowner.items()],
                       async_allocator_sources=list(async_owners.items()),**timing)
            return value
        k.around(mod.OffloadingConnectorScheduler,"get_num_new_matched_tokens",lookup)
    def scheduler(mod):
        def add(fn,self,req):
            ids=[identities.setdefault(h,len(identities)) for h in req.block_hashes]
            k.emit("prompt_pages",rid=req.request_id,ids=ids)
            return fn(self,req)
        k.around(mod.Scheduler,"add_request",add)
    wrap("vllm.v1.core.kv_cache_manager",pages)
    wrap("vllm.v1.core.block_pool",pool)
    wrap("vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler",conn)
    wrap("vllm.v1.core.sched.scheduler",scheduler)
