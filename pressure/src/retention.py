"""Soft, bounded TTL on just-released valid GPU blocks. Reclaim all leases before low-headroom allocation."""
import collections
import os
import time
from kvhooks import around,emit
def install(installers):
    name="vllm.v1.core.kv_cache_manager"
    original=installers.get(name)
    def attach(mod):
        if original:original(mod)
        def expire(self,force=False):
            queue=getattr(self,"_pressure_leases",None)
            if queue is None:
                queue=self._pressure_leases=collections.deque()
                self._pressure_ids=set()
            now=time.monotonic()
            while queue and (force or queue[0][0]<=now):
                _,blocks=queue.popleft()
                self.block_pool.free_blocks(blocks)
                if os.getenv("KV_EVENT_DIR"):emit("policy",policy="ttl_reclaim",pages=len(blocks),forced=force)
                self._pressure_ids.difference_update(b.block_id for b in blocks)
        def hold(self,request_id,blocks,path):
            expire(self)
            p=self.block_pool
            pages=[block for block in blocks if not block.is_null and block.block_hash is not None and block.ref_cnt==1 and block.block_id not in self._pressure_ids]
            size=p.num_gpu_blocks
            if pages and len(pages)+len(self._pressure_ids)<=size//8 and p.get_num_free_blocks()>size//5:
                p.touch(pages)
                self._pressure_leases.append((time.monotonic()+.25,pages))
                self._pressure_ids.update(b.block_id for b in pages)
                if os.getenv("KV_EVENT_DIR"):emit("policy",policy="ttl_grant",rid=request_id,pages=len(pages),path=path)
        mod.KVCacheManager.pressure_hold_released=hold
        def free(fn,self,request):
            groups=self.get_blocks(request.request_id).blocks
            hold(self,request.request_id,(b for group in groups for b in group),"direct")
            return fn(self,request)
        def alloc(fn,self,request,*a,**kw):
            expire(self,force=self.block_pool.get_num_free_blocks()<self.block_pool.num_gpu_blocks//5)
            return fn(self,request,*a,**kw)
        def reset(fn,self,*a,**kw):
            expire(self,True);return fn(self,*a,**kw)
        around(mod.KVCacheManager,"free",free);around(mod.KVCacheManager,"allocate_slots",alloc)
        if hasattr(mod.KVCacheManager,"reset_prefix_cache"):around(mod.KVCacheManager,"reset_prefix_cache",reset)
    installers[name]=attach
