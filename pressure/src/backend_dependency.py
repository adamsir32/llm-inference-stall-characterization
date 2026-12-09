"""Time the installed vLLM batch-copy operator at the observed long LATS restore size."""
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

PAGE=2**21
PAGES=971

def offsets(fragment):
    # Each CPU page has the same permuted GPU destination under either entry size.
    destination=(np.arange(PAGES,dtype=np.int64)*97+13)%PAGES
    assert len(np.unique(destination))==PAGES and PAGE%fragment==0
    sub=np.arange(0,PAGE,fragment,dtype=np.int64)
    src=(np.arange(PAGES,dtype=np.int64)[:,None]*PAGE+sub).ravel()
    dst=(destination[:,None]*PAGE+sub).ravel()
    return src,dst,np.argsort(destination)

def run(repeat,out):
    import torch
    from vllm import _custom_ops as ops
    torch.set_num_threads(1)
    host=torch.empty((PAGES,PAGE),dtype=torch.uint8,pin_memory=True)
    gpu=torch.empty_like(host,device="cuda")
    source=host.numpy()
    random_bytes=np.random.default_rng(510)
    for page in source:page[:]=random_bytes.integers(0,256,PAGE,dtype=np.uint8)
    digest=hashlib.sha256(source).hexdigest()
    controls={}
    for fragment in (2**16,PAGE):
        starts,ends,inverse=offsets(fragment)
        controls[fragment]=tuple(torch.from_numpy(a) for a in
            (starts+host.data_ptr(),ends+gpu.data_ptr(),np.full(len(starts),fragment,dtype=np.int64)))
    copy=torch.cuda.Stream()
    side=torch.cuda.Stream()
    with torch.cuda.stream(side):torch.cuda._sleep(1_000_000)
    side.synchronize()
    with torch.cuda.stream(copy):
        ops.swap_blocks_batch(*controls[PAGE],True)
    copy.synchronize()
    cases=list(itertools.product((2**16,PAGE),(True,False),("ready","independent","dependent"),range(3)))
    random.Random(990+repeat).shuffle(cases)
    for fragment,any_order,dependency,trial in cases:
        vectors=controls[fragment]
        reference,gate_start,gate_end,start,end=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
        gpu.zero_()
        torch.cuda.synchronize()
        reference.record(copy)
        reference.synchronize()
        with torch.cuda.stream(side):
            gate_start.record()
            if dependency!="ready":torch.cuda._sleep(100_000_000)
            gate_end.record()
        with torch.cuda.stream(copy):
            if dependency=="dependent":copy.wait_event(gate_end)
            start.record()
            wall0=time.monotonic_ns();cpu0=time.thread_time_ns()
            ops.swap_blocks_batch(*vectors,any_order)
            cpu_ns=time.thread_time_ns()-cpu0;wall_ns=time.monotonic_ns()-wall0
            gate_complete_at_query=gate_end.query()
            end.record()
        end.synchronize();gate_end.synchronize()
        valid=True
        for i in range(0,PAGES,8):
            actual=gpu[i:i+8].cpu().numpy()
            if not np.array_equal(actual,source[inverse[i:i+8]]):valid=False;break
        row=dict(rep=repeat,trial=trial,bytes=PAGES*PAGE,fragment=fragment,entries=len(vectors[0]),
                 access_order="ANY" if any_order else "STREAM",dependency=dependency,source_sha256=digest,
                 thread_ms=cpu_ns/1e6,wall_ms=wall_ns/1e6,gate_complete_at_query=gate_complete_at_query,
                 gate_start_ms=reference.elapsed_time(gate_start),gate_end_ms=reference.elapsed_time(gate_end),
                 copy_before_ms=reference.elapsed_time(start),copy_after_ms=reference.elapsed_time(end),
                 verified=valid)
        with out.open("a") as file:file.write(json.dumps(row)+"\n")
        if not valid:raise ValueError("destination byte mismatch")

if __name__=="__main__":run(int(sys.argv[1]),Path(sys.argv[2]))
