"""Byte-matched copy-only control in the same worker and CUDA context as the online decode."""
import json
import os
from pathlib import Path
import re
import time


def install(installers):
    from kvhooks import around
    module_name = "vllm.v1.worker.gpu.model_runner"
    previous = installers.get(module_name)
    control = Path(os.environ["PRESSURE_COUNTERFACT"])
    clock = time.monotonic_ns

    def attach(module):
        if previous:
            previous(module)
        import torch
        from vllm import _custom_ops as ops
        state = {"tag": "", "parts": [], "done": 0}
        log = None
        trace=None
        if os.getenv("KV_EVENT_DIR"):
            import ctypes
            import hashlib
            library=Path(os.getenv("PRESSURE_COUNTERFACT_CUPTI") or
                         Path(os.environ["HISTORY"]).parent/"stall_phase2_20261207/local/collector13.so")
            trace=ctypes.CDLL(str(library))
            trace.begin.argtypes=[ctypes.c_char_p];trace.begin.restype=None
            trace.finish.argtypes=[];trace.finish.restype=None
            library_sha=hashlib.sha256(library.read_bytes()).hexdigest()

        def record(kind, **fields):
            nonlocal log
            if log is None:
                log = (control/"counterfact.jsonl").open("a", buffering=1)
            log.write(json.dumps(dict(kind=kind, tag=state["tag"], t=clock(), **fields))+"\n")

        def setup(tag):
            if "stream" not in state:
                capacity = 2*2**30 + 16*2**20
                state["src"] = torch.full((capacity,), 37, dtype=torch.uint8, pin_memory=True)
                state["dst"] = torch.empty((capacity,), dtype=torch.uint8, device="cuda")
                state["stream"] = torch.cuda.Stream()
                if trace is not None:
                    state["marker_src"]=torch.full((3217,),73,dtype=torch.uint8,pin_memory=True)
                    state["marker_dst"]=torch.empty((3217,),dtype=torch.uint8,device="cuda")
            spec = json.loads((control/"cf-spec.json").read_text())
            if spec["tag"] != tag:
                raise ValueError("counterfactual spec identity mismatch")
            state["tag"], state["parts"], state["done"] = tag, [], 0
            if trace is not None:
                state["target"]=re.compile(re.escape(tag)+r"-(?:peer|donor)\d+(?:-|$)")
            stream = state["stream"]
            start = 0
            for size in spec["lengths"]:
                if start+size > state["dst"].numel() or size % 65536:
                    raise ValueError("control footprint")
                count = size//65536
                offsets = torch.arange(count, dtype=torch.int64, device="cpu")*65536+start
                # The cold pinned source remains immutable until all events complete.
                state["parts"].append((size, offsets+state["src"].data_ptr(), offsets+state["dst"].data_ptr(),
                                       torch.full((count,),65536,dtype=torch.int64,device="cpu")))
                start += size
            with torch.cuda.stream(stream):
                state["dst"][:start].zero_()
                if trace is not None:state["marker_dst"].zero_()
            stream.synchronize()
            record("prepared", bytes=start)

        def progress():
            if state["done"]>=len(state["parts"]) or not (control/"cf-go.json").exists():
                return
            release=json.loads((control/"cf-go.json").read_text())
            if release["tag"]!=state["tag"]:
                return
            stream=state["stream"]
            while state["done"]<len(state["parts"]):
                i=state["done"]
                if clock()<release["times"][i]:
                    break
                size,src,dst,sizes=state["parts"][i]
                begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                t0,c0=clock(),time.thread_time_ns()
                with torch.cuda.stream(stream):
                    begin.record()
                    ops.swap_blocks_batch(src,dst,sizes,True)
                    end.record()
                state.setdefault("events",[]).append((i,begin,end))
                record("submitted", index=i, bytes=size, entries=len(sizes), due=release["times"][i],
                       start=t0, end=clock(), thread_ns=time.thread_time_ns()-c0)
                state["done"]+=1

        def step(fn,self,output,*args,**kwargs):
            ids=list(output.num_scheduled_tokens)
            # The controller clears and checks data outside all foreground timing windows.
            clear=next((r for r in ids if "CF-clear-" in r),None)
            if clear:
                spec=json.loads((control/"cf-spec.json").read_text())
                if state["tag"]!=spec["tag"]:
                    setup(spec["tag"])
            check=any("CF-check-" in r for r in ids)
            if trace is not None and state["tag"] and not state.get("capturing") and any(state["target"].search(r) for r in ids):
                folder=control/("cupti-counterfactual-"+state["tag"])
                folder.mkdir()
                torch.cuda.synchronize()
                trace.begin(os.fsencode(folder))
                state["capturing"]=True
                record("capture_open",collector_sha256=library_sha)
            if check:
                if state.get("capturing"):
                    # All timed requests have returned. Bind this private stream to its CUPTI ID.
                    with torch.cuda.stream(state["stream"]):
                        t0=clock()
                        state["marker_dst"].copy_(state["marker_src"],non_blocking=True)
                        t1=clock()
                    torch.cuda.synchronize()
                    trace.finish()
                    state["capturing"]=False
                    ok=bool(state["marker_dst"].eq(73).all().item())
                    record("stream_marker",start=t0,end=t1,bytes=3217,ok=ok)
                    if not ok:raise RuntimeError("CUPTI stream marker payload")
                    record("capture_close")
                for i,begin,end in state.pop("events",[]):
                    end.synchronize()
                    record("event",index=i,device_ms=begin.elapsed_time(end))
                if state["done"]:
                    n=sum(p[0] for p in state["parts"][:state["done"]])
                    # Each transferred 64 KiB entry is checked at both ends; the graph and real-KV
                    # families have separate exhaustive payload/logits checks.
                    target=state["dst"][:n].view(-1,65536)
                    ok=bool((target[:,0]==37).all().item() and (target[:,-1]==37).all().item())
                    record("verified",bytes=n,ok=ok)
                    if not ok:raise ValueError("injected H2D content")
            elif not clear and any("-peer" in r or "-donor" in r for r in ids):
                progress()
            return fn(self,output,*args,**kwargs)
        around(module.GPUModelRunner,"execute_model",step)
    installers[module_name]=attach
