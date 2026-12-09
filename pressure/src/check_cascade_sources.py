"""CPU regression for later Decode evictions by a request that previously restored KV."""
import sys
from threading import local
from types import ModuleType, SimpleNamespace


def main():
    hooks=ModuleType("kvhooks")
    hooks.local=local()
    events=[]
    def around(cls,name,wrap):
        original=getattr(cls,name)
        setattr(cls,name,lambda self,*args,**kw:wrap(original,self,*args,**kw))
    hooks.around=around
    hooks.emit=lambda kind,**data:events.append(data)
    sys.modules["kvhooks"]=hooks
    from cascade import install

    class Pool:
        def _maybe_evict_cached_block(self,block):return True
    class Manager:
        def allocate_slots(self,request,*args,**kw):
            Pool()._maybe_evict_cached_block(SimpleNamespace(block_hash=request.target+b'0000'))
    class Connector:
        def get_num_new_matched_tokens(self,request,local_tokens):return request.external,True

    wrappers={}
    install(wrappers)
    wrappers['vllm.v1.core.kv_cache_manager'](SimpleNamespace(KVCacheManager=Manager))
    wrappers['vllm.v1.core.block_pool'](SimpleNamespace(BlockPool=Pool))
    wrappers['vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler'](SimpleNamespace(OffloadingConnectorScheduler=Connector))
    manager,connector=Manager(),Connector()
    owner=SimpleNamespace(request_id='owner',target=b'a',external=16,block_hashes=[b'z'])
    connector.get_num_new_matched_tokens(owner,0)
    manager.allocate_slots(owner,0,delay_cache_blocks=True,num_external_computed_tokens=16)
    owner.target=b'b';manager.allocate_slots(owner,16)
    owner.target=b'c';manager.allocate_slots(owner,0,0,None,0,16,True)
    owner.target=b'd';manager.allocate_slots(owner,0,delay_cache_blocks=True,num_external_computed_tokens=0)
    reader=SimpleNamespace(request_id='reader',external=64,block_hashes=[b'a',b'b',b'c',b'd'])
    connector.get_num_new_matched_tokens(reader,0)
    result=events[-1]
    assert result['checked']==result['matched']==4
    assert sum(n for _,flag,_,n in result['source'] if flag)==4
    assert result['async_allocator_sources']==[('owner',2)]
    assert hooks.local.alloc_rid is None and not hooks.local.async_alloc
    print('verified ordinary Decode and asynchronous allocation sources separately')


if __name__=='__main__':main()
