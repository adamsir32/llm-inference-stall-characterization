"""Open bounded CUPTI windows on naturally scheduled large restores in a separate real-agent process."""
import ctypes
import os
from pathlib import Path
import time
import kvhooks as k

def install(installers):
    name="vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker"
    previous=installers.get(name)
    def observe(module):
        if previous:previous(module)
        collector=None
        active=None
        index=0
        last_close=0
        def close():
            nonlocal active,last_close
            if active is None:return
            import torch
            end=time.monotonic_ns()
            torch.cuda.synchronize()
            collector.finish()
            k.emit("burst_close",window=active,window_end=end,flush_end=time.monotonic_ns())
            last_close=time.monotonic_ns()
            active=None
        def start(original,self,metadata):
            nonlocal collector,active,index
            now=time.monotonic_ns()
            if active is not None and now>=active:
                close()
            large=[int(j) for j,entry in metadata.load_jobs.items() if len(entry.dst_spec.block_ids)>=512]
            if large and active is None and index<6 and now-last_close>=250_000_000:
                if collector is None:
                    collector=ctypes.CDLL(os.environ["PRESSURE_BURST_LIB"])
                    collector.begin.argtypes=[ctypes.c_char_p]
                    collector.begin.restype=None
                    collector.finish.argtypes=[]
                    collector.finish.restype=None
                folder=Path(os.environ["KV_EVENT_DIR"])/f"cupti-burst-{index}"
                folder.mkdir()
                collector.begin(os.fsencode(folder))
                opened=time.monotonic_ns()
                active=opened+750_000_000
                k.emit("burst_open",window=active,index=index,opened=opened,trigger_jobs=large)
                index+=1
            return original(self,metadata)
        def shutdown(original,self,*args,**kwargs):
            close()
            return original(self,*args,**kwargs)
        k.around(module.OffloadingConnectorWorker,"start_kv_transfers",start)
        k.around(module.OffloadingConnectorWorker,"shutdown",shutdown)
    installers[name]=observe
