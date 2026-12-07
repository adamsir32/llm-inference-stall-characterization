"""Capture only Scheduler.run_batch calls that declare Decode on a real request batch."""
import csv
import ctypes
import functools
import importlib.abc
import importlib.machinery
import os
import sys
import threading
import time
from pathlib import Path

def install():
    import torch
    from topology import enable

    out=Path(os.environ['STALL_SGL_WORKER_TRACE'])
    flag=out/'arm'
    col=ctypes.CDLL(str(Path('local/collector.so').resolve()))
    capture=torch.cuda.CUDAGraph.capture_begin
    def first_capture(g,*args,**kwargs):
        torch.cuda.CUDAGraph.capture_begin=capture
        enable(out)
        return torch.cuda.CUDAGraph.capture_begin(g,*args,**kwargs)
    torch.cuda.CUDAGraph.capture_begin=first_capture
    count=0
    on=False
    done=False
    rows=[]
    def wrap(fn,label):
        @functools.wraps(fn)
        def call(obj,*args,**kwargs):
            nonlocal count,on,done
            if label=='run_batch' and not done and flag.exists():
                batch=args[0] if args else kwargs['batch']
                if batch.forward_mode.is_decode():
                    count+=1
                    if count==12:
                        torch.cuda.synchronize()
                        col.begin(os.fsencode(str(out)))
                        on=True
                    if count==24:
                        torch.cuda.synchronize()
                        col.finish()
                        on=False
                        done=True
                        with (out/'sg_hooks.csv').open('w',newline='') as f:
                            w=csv.writer(f);w.writerow(['step','label','thread','start','end','depth']);w.writerows(rows)
            if not on:return fn(obj,*args,**kwargs)
            step=count
            nd=getattr(depth,'value',0)
            depth.value=nd+1
            t=time.perf_counter_ns()
            try:return fn(obj,*args,**kwargs)
            finally:
                rows.append((step,label,threading.get_native_id(),t,time.perf_counter_ns(),nd))
                depth.value=nd
        return call
    depth=threading.local()
    torch.cuda.CUDAGraph.replay=wrap(torch.cuda.CUDAGraph.replay,'replay')
    target='sglang.srt.managers.scheduler'
    def attach(module):
        for name in ('get_next_batch_to_run','update_running_batch','run_batch','process_batch_result','recv_requests'):
            orig=getattr(module.Scheduler,name,None)
            if orig is not None:setattr(module.Scheduler,name,wrap(orig,name))
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target_module=None):
            if fullname!=target:return None
            spec=importlib.machinery.PathFinder.find_spec(fullname,path)
            loader=spec.loader
            execute=loader.exec_module
            def load(module):
                execute(module)
                attach(module)
            loader.exec_module=load
            return spec
    if target in sys.modules:attach(sys.modules[target])
    else:sys.meta_path.insert(0,Finder())
