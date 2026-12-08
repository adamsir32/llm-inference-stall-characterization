"""Count every allocator checkout inside allocate_slots, including external-computed prefix blocks."""
import kvhooks as k
def install(installers,observed):
    names=("vllm.v1.core.kv_cache_manager","vllm.v1.core.block_pool")
    orig_manager,orig_pool=(installers.get(n) for n in names)
    def manager(mod):
        if orig_manager:orig_manager(mod)
        def alloc(fn,self,req,*args,**kw):
            k.local.checkout_count=0
            try:
                result=fn(self,req,*args,**kw)
                n=k.local.checkout_count
                if result is not None:
                    if observed:k.emit("alloc_physical",rid=req.request_id,n=n)
                    if getattr(k.local,"new_page_ledger",None) is not None:k.local.new_page_ledger[req.request_id]=n
                return result
            finally:k.local.checkout_count=None
        k.around(mod.KVCacheManager,"allocate_slots",alloc)
    def pool(mod):
        if orig_pool:orig_pool(mod)
        def get(fn,self,*a,**kw):
            result=fn(self,*a,**kw)
            if getattr(k.local,"checkout_count",None) is not None:k.local.checkout_count+=len(result)
            return result
        k.around(mod.BlockPool,"get_new_blocks",get)
    installers[names[0]]=manager;installers[names[1]]=pool
