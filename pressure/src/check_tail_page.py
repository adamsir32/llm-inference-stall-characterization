"""Confirm prompt-boundary selection and forwarding of the native lookup budget on a CPU fixture."""
from types import SimpleNamespace as NS
from unittest.mock import patch
from tail_page import install


def exercise(local):
    calls=[];events=[]
    group=NS(tokens_per_chunk=16)
    class Connector:
        config=NS(kv_group_configs=(group,),tokens_per_hash=16)
        def _lookup(self,req_status,max_num_new_tokens=None):
            calls.append(max_num_new_tokens)
            return 16 if max_num_new_tokens is None else min(16,max_num_new_tokens)
    def around(cls,method,observer):
        original=getattr(cls,method)
        setattr(cls,method,lambda self,*a,**kw:observer(original,self,*a,**kw))
    kv=NS(around=around,emit=lambda kind,**row:events.append(row))
    hooks={}
    with patch.dict("sys.modules",{"kvhooks":kv}):install(hooks,local,True)
    hooks["vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler"](NS(OffloadingConnectorScheduler=Connector))
    c=Connector()
    req=NS(num_tokens=8192,num_prompt_tokens=8192,request_id="r",get_max_cache_hit_length=lambda:8191)
    s=NS(req=req,num_locally_computed_tokens=8176)
    assert c._lookup(s)==(0 if local else 16)
    assert c._lookup(s,max_num_new_tokens=8)==(0 if local else 8)
    req.num_tokens=8193
    assert c._lookup(s,max_num_new_tokens=3)==3
    req.num_tokens=8192;s.num_locally_computed_tokens=8160
    assert c._lookup(s)==16
    assert calls==([0,0,3,None] if local else [None,8,3,None])
    assert len(events)==2 and all(r["selected_local"]==local for r in events)


if __name__=="__main__":
    for local in (False,True):exercise(local)
    print("aligned prompt and native lookup budget checks passed")
