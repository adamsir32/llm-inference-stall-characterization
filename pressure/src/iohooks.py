"""Matched background copy in the model worker. Bracket the actual output tensor copy call sites."""
import ctypes
import json
import os
from pathlib import Path
import re
import threading
import time

clock=time.monotonic_ns
tls=threading.local()
def emit(kind,**data):
    if not hasattr(tls,"sink"):
        tls.sink=open(Path(os.environ["PRESSURE_IO"])/f"io-{os.getpid()}.jsonl","a",buffering=1)
    tls.sink.write(json.dumps(dict(kind=kind,t=clock(),tid=threading.get_native_id(),**data),separators=(",",":"))+"\n")

def install(installers):
    from kvhooks import around
    rname="vllm.v1.worker.gpu.model_runner"
    old=installers.get(rname)
    def runner(mod):
        if old:old(mod)
        import torch
        if os.getenv("PRESSURE_PRIORITY"):
            def create(fn,self,*a,**kw):
                result=fn(self,*a,**kw)
                self.output_copy_stream=torch.cuda.Stream(device=self.device,priority=-1)
                return result
            around(mod.GPUModelRunner,"__init__",create)
        state={"tag":None,"buffers":None,"trace":None,"captures":set(),"step":0}
        def finish():
            if state["tag"] is None:return
            if state["buffers"]:
                for d,(h,g,stream,events) in state["buffers"].items():
                    stream.synchronize()
                    while events:
                        begin,end=events.pop(0)
                        emit("copy_event",tag=state["tag"],d=d,ms=begin.elapsed_time(end))
                    if state["parts"].get(d,0):
                        val=int((h if d=="d2h" else g)[0].item())
                        emit("byte_sample",tag=state["tag"],d=d,value=val,ok=val==(19 if d=="d2h" else 73))
            if state["trace"] is not None:
                torch.cuda.synchronize();state["trace"].finish();state["trace"]=None
            state["tag"]=None
        def step(fn,self,output,*a,**kw):
            ids=list(output.num_scheduled_tokens)
            match=next((re.search(r"F-(none|both|d2h|h2d)-(\d+)-(\d+)-(\d+)",rid) for rid in ids if "F-" in rid),None)
            tag=match.group() if match else None
            if tag!=state["tag"]:
                finish()
                if tag:
                    state.update(tag=tag,step=0,parts={})
                    if state["buffers"] is None:
                        state["buffers"]={}
                        for d in ("h2d","d2h"):
                            h=torch.full((128*2**20,),73 if d=="h2d" else 0,dtype=torch.uint8,pin_memory=True)
                            g=torch.full_like(h,0 if d=="h2d" else 19,device="cuda")
                            state["buffers"][d]=(h,g,torch.cuda.Stream(),[])
                        torch.cuda.synchronize()
                    if os.getenv("PRESSURE_PROFILE") and match[4]!="900" and match[1] not in state["captures"]:
                        state["captures"].add(match[1])
                        folder=Path(os.environ["PRESSURE_IO"])/("cupti-"+tag)
                        folder.mkdir()
                        lib=ctypes.CDLL(os.environ["PRESSURE_PROFILE"]);torch.cuda.synchronize();lib.begin(os.fsencode(folder));state["trace"]=lib
            tls.tag=tag
            if tag:
                state["step"]+=1
                for d,(h,g,stream,events) in state["buffers"].items():
                    if match[1] not in (d,"both"):continue
                    while events and events[0][1].query():
                        begin,end=events.pop(0)
                        emit("copy_event",tag=tag,d=d,ms=begin.elapsed_time(end))
                    depth=int(match[3]);size=int(match[2])*2**20
                    submitted=0
                    with torch.cuda.stream(stream):
                        while len(events)<depth:
                            offset=(state["parts"].get(d,0)%(h.numel()//size))*size
                            begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                            src,dst=(g,h) if d=="d2h" else (h,g)
                            begin.record();dst[offset:offset+size].copy_(src[offset:offset+size],non_blocking=True);end.record()
                            events.append((begin,end));submitted+=1;state["parts"][d]=state["parts"].get(d,0)+1
                    if submitted:emit("injected",tag=tag,d=d,bytes=submitted*size,step=state["step"])
                if state["step"]==20 and state["trace"] is not None:
                    torch.cuda.synchronize();state["trace"].finish();state["trace"]=None
            return fn(self,output,*a,**kw)
        around(mod.GPUModelRunner,"execute_model",step)
    installers[rname]=runner
    def output(mod):
        import torch
        time_ready=os.getenv("PRESSURE_OUTPUT_READY")=="1"
        original=mod.async_copy_to_np
        def copy(tensor,*a,**kw):
            mark=getattr(tls,"ready_marks",None) if time_ready and tensor is getattr(tls,"ids",None) else None
            if mark is not None:mark["before"].record(mark["stream"])
            t0,c0=clock(),time.thread_time_ns()
            val=original(tensor,*a,**kw)
            end=clock()
            thread_ns=time.thread_time_ns()-c0
            if mark is not None:
                mark["after"].record(mark["stream"])
                mark["copy_start"]=t0
            if getattr(tls,"tag",None):
                emit("output_copy",tag=tls.tag,start=t0,end=end,thread_ns=thread_ns,
                     field="sampled_token_ids" if tensor is getattr(tls,"ids",None) else "counts_or_aux",
                     bytes=tensor.numel()*tensor.element_size())
            return val
        mod.async_copy_to_np=copy
        def create(fn,self,model_runner_output,sampler_output,*a,**kw):
            tls.ids=sampler_output.sampled_token_ids
            self._pressure_tag=getattr(tls,"tag",None)
            if not time_ready or not self._pressure_tag or self._pressure_tag.endswith("-900"):
                return fn(self,model_runner_output,sampler_output,*a,**kw)
            main=kw["main_stream"] if "main_stream" in kw else a[1]
            stream=kw["copy_stream"] if "copy_stream" in kw else a[2]
            marks={name:torch.cuda.Event(enable_timing=True) for name in ("main","before","after")}
            marks.update(stream=stream,copy_start=None)
            marks["main"].record(main)
            self._pressure_ready=tls.ready_marks=marks
            try:return fn(self,model_runner_output,sampler_output,*a,**kw)
            finally:tls.ready_marks=None
        def get(fn,self,*a,**kw):
            t0,c0=clock(),time.thread_time_ns()
            ans=fn(self,*a,**kw)
            if getattr(self,"_pressure_tag",None):
                emit("worker_output",tag=self._pressure_tag,start=t0,end=clock(),thread_ns=time.thread_time_ns()-c0)
            marks=getattr(self,"_pressure_ready",None)
            if marks is not None:
                main,before,after,copy_start=(marks[k] for k in ("main","before","after","copy_start"))
                if copy_start is None or not after.query():raise RuntimeError("output readiness event missing at native completion")
                emit("output_ready",tag=self._pressure_tag,copy_start=copy_start,
                     main_to_before_us=main.elapsed_time(before)*1000,before_to_after_us=before.elapsed_time(after)*1000,
                     main_to_after_us=main.elapsed_time(after)*1000)
                self._pressure_ready=None
            return ans
        around(mod.AsyncOutput,"__init__",create);around(mod.AsyncOutput,"get_output",get)
    installers["vllm.v1.worker.gpu.async_utils"]=output
