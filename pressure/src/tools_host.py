"""Run read-only source tools, syntax compilation, CPU hashing and explicitly measured memory-copy traffic."""
import ast
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import sys
import time

def work(spec):
    idx,end=spec
    path=next((Path.cwd().parent/"inference_stalls_v1/local/vlatest/lib").glob("python*/site-packages/vllm/v1/core/sched/scheduler.py"))
    src=path.read_bytes();src_text=src.decode()
    buf=bytearray(24*1024**2);target=bytearray(len(buf))
    ops=["read","ast","compile","hash","memory"]
    rows=[];j=idx
    while time.monotonic()<end:
        name=ops[j%len(ops)];j+=1
        start,thread=time.monotonic_ns(),time.thread_time_ns()
        if name=="read":result=len(path.read_bytes());size=len(src)
        if name=="ast":result=len(ast.parse(src_text).body);size=len(src)
        if name=="compile":result=len(compile(src_text,"vllm_scheduler.py","exec").co_consts);size=len(src)
        if name=="hash":result=hashlib.sha256(src*8).hexdigest();size=len(src)*8
        if name=="memory":target[:]=buf;result=target[-1];size=2*len(buf)
        rows.append(dict(pid=os.getpid(),tool=name,t0=start,t1=time.monotonic_ns(),thread_ns=time.thread_time_ns()-thread,bytes=size,result=result))
    return rows
if __name__=="__main__":
    out=Path(sys.argv[1]);workers=int(sys.argv[2]);duration=float(sys.argv[3])
    with mp.Pool(workers) as pool:result=pool.map(work,[(i,time.monotonic()+duration) for i in range(workers)])
    out.write_text(json.dumps(result))
