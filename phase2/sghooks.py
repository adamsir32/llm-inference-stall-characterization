"""Target SGLang's worker replay and scheduler in one isolated, single-GPU profiling process."""
import csv,ctypes,importlib.abc,importlib.machinery,os,sys,time,threading,functools
from pathlib import Path
def install():
    import torch
    from topology import enable
    out=Path(os.environ['STALL_SGL_WORKER_TRACE']);flag=out/'arm'
    mode=os.environ['STALL_SGL_MODE'];raw=[];on=False;count=0;finished=False
    original=torch.cuda.CUDAGraph.replay
    if mode=='cupti':
        col=ctypes.CDLL(str(Path('local/collector.so').resolve()))
        capture=torch.cuda.CUDAGraph.capture_begin
        def first_capture(g,*args,**kwargs):
            torch.cuda.CUDAGraph.capture_begin=capture
            enable(out)
            return torch.cuda.CUDAGraph.capture_begin(g,*args,**kwargs)
        torch.cuda.CUDAGraph.capture_begin=first_capture
    def replay(g):
        nonlocal count,on,finished
        if not finished and (on or flag.exists()):
            count+=1
            if count==8:
                torch.cuda.synchronize()
                if mode=='cupti':col.begin(os.fsencode(str(out)))
                elif mode in ('node','graph'):torch.cuda.cudart().cudaProfilerStart()
                on=True
        if on:torch.cuda.nvtx.range_push('P2_step_'+str(count))
        t=time.perf_counter_ns();res=original(g);end=time.perf_counter_ns()
        if on:
            raw.append((count,'replay',threading.get_native_id(),t,end))
            torch.cuda.nvtx.range_pop()
            if count==24:
                torch.cuda.synchronize()
                if mode=='cupti':col.finish()
                elif mode in ('node','graph'):torch.cuda.cudart().cudaProfilerStop()
                on=False;finished=True
                with (out/'sg_hooks.csv').open('w',newline='') as f:
                    w=csv.writer(f);w.writerow(['step','label','thread','start','end']);w.writerows(raw)
        return res
    torch.cuda.CUDAGraph.replay=replay
    target='sglang.srt.managers.scheduler'
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target_module=None):
            if fullname!=target:return None
            spec=importlib.machinery.PathFinder.find_spec(fullname,path)
            loader=spec.loader
            execute=loader.exec_module
            def load(module):
                execute(module)
                for name in ('get_next_batch_to_run','update_running_batch','run_batch','process_batch_result','recv_requests'):
                    orig=getattr(module.Scheduler,name,None)
                    if orig is None:continue
                    def instrument(fn,label):
                        @functools.wraps(fn)
                        def call(*args,**kwargs):
                            if not on:return fn(*args,**kwargs)
                            t=time.perf_counter_ns()
                            try:return fn(*args,**kwargs)
                            finally:raw.append((count,label,threading.get_native_id(),t,time.perf_counter_ns()))
                        return call
                    setattr(module.Scheduler,name,instrument(orig,name))
            loader.exec_module=load;return spec
    sys.meta_path.insert(0,Finder())
