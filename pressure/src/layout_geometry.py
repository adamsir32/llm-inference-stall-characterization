"""Observe the registered block views and copy plans once at startup in single-rank layout trials."""
import json
import os
from pathlib import Path

import kvhooks


def describe(caches,worker):
    tensors=[]
    for field in caches.tensors:
        t=field.tensor
        tensors.append(dict(shape=list(t.shape),element_bytes=t.element_size(),
                            stride=list(t.stride()),page_bytes=field.page_size_bytes))
    handlers={}
    for key,attr in (("load","_load_handler"),("store","_store_handler")):
        handler=getattr(worker,attr,None)
        if handler is not None:
            handlers[key]=dict(fill=getattr(handler._fill_group_ops,"__name__",None),
                               transfer=getattr(handler._swap_blocks_batch,"__name__",None))
    return dict(tensors=tensors,group_refs=[[dict(index=r.tensor_idx,page_bytes=r.page_size_bytes)
                for r in group] for group in caches.group_data_refs],handlers=handlers)


def install(installers):
    name="vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker"
    previous=installers.get(name)
    def attach(module):
        if previous:previous(module)
        def initialize(fn,self,kv_caches):
            result=fn(self,kv_caches)
            record=describe(kv_caches,self.worker)
            out=Path(os.environ["PRESSURE_LAYOUT_LOG"])/f"layout-{os.getpid()}.json"
            out.write_text(json.dumps(record,separators=(",",":")))
            return result
        kvhooks.around(module.OffloadingConnectorWorker,"_init_worker",initialize)
    installers[name]=attach
