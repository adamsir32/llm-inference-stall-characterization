"""Bracket activity tracing on the exact same live decode graph and static buffers."""
import csv
import ctypes
import os
import time
from pathlib import Path
import torch
from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager

def install(out):
    base=ModelCudaGraphManager.run_fullgraph
    target=[]
    def clock():
        try:
            import pynvml as n
            n.nvmlInit();dev=n.nvmlDeviceGetHandleByIndex(0)
            return n.nvmlDeviceGetClockInfo(dev,n.NVML_CLOCK_SM),n.nvmlDeviceGetPowerUsage(dev)
        except Exception:return None,None
    @torch.inference_mode()
    def observe(self,desc):
        r=base(self,desc)
        if not target or desc.num_tokens!=target[0]:return r
        b,l=target;target.clear()
        graph=self.graphs[desc]
        expected=self.hidden_states[:b].clone()
        collect=ctypes.CDLL(str(Path('local/collector.so').resolve()))
        on=out/'traced';on.mkdir(exist_ok=True)
        rows=[]
        for mode in ('before','on','after'):
            torch.cuda.synchronize()
            if mode=='on':collect.begin(os.fsencode(str(on)))
            for _ in range(4):graph.replay()
            torch.cuda.synchronize()
            sm0,pw0=clock()
            for i in range(16):
                x,y=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                x.record();lo=time.perf_counter_ns();graph.replay();hi=time.perf_counter_ns();y.record();y.synchronize()
                rows.append(dict(B=b,L=l,mode=mode,rep=i,device_us=1000*x.elapsed_time(y),host_submit_us=(hi-lo)/1e3,sm_MHz=sm0,power_mW=pw0))
            if mode=='on':collect.finish()
            torch.testing.assert_close(self.hidden_states[:b],expected,atol=0,rtol=0)
        with (out/'crossover.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
        return r
    ModelCudaGraphManager.run_fullgraph=observe
    def arm(b,l):target[:]=[b,l]
    return arm
