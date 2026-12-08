"""CPU-only test of the exact installed descriptor-fill functions on controlled address layouts."""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
import time
from types import SimpleNamespace
from typing import NamedTuple
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument("worker",type=Path);parser.add_argument("block",type=int);parser.add_argument("output",type=Path)
a=parser.parse_args()
source=a.worker.read_text()
tree=ast.parse(source)
wanted={"compute_sub_block_ptrs","CopyPlan"}
nodes=[n for n in tree.body if getattr(n,"name",None) in wanted]
handler=next(n for n in tree.body if getattr(n,"name",None)=="SingleDirectionOffloadingHandler")
nodes.extend(n for n in handler.body if getattr(n,"name","") in ("_fill_direct_ops","_fill_canonical_ops"))
assert len(nodes)==4
module=ast.Module(body=nodes,type_ignores=[])
ns={"np":np,"NamedTuple":NamedTuple}
exec(compile(module,str(a.worker),"exec"),ns)
class TensorLayout:
    def __init__(self,ptr,row):self.ptr=ptr;self.row=row;self.shape=(1,row)
    def data_ptr(self):return self.ptr
    def stride(self,axis):return self.row
def build(mib,refs,frags,canonical):
    total=mib*2**20;pages=total//(2*2**20);frag=2*2**20//(refs*frags)
    page_size=frag*frags
    pointers=[];tensors=[];layers=[];plans=[]
    rng=np.random.default_rng(901+a.block)
    host_ids=rng.permutation(pages).astype(np.int64)
    dev_ids=rng.permutation(pages).astype(np.int64)
    for i in range(refs):
        tensors.append(TensorLayout((i+1)*2**36,page_size))
        pointers.append((i+1)*2**40+dev_ids*page_size)
        layers.append(SimpleNamespace(tensor_idx=i,page_size_bytes=page_size,mapping=SimpleNamespace(num_writers=1)))
        offsets=np.arange(frags,dtype=np.uint64)*frag
        plans.append(ns["CopyPlan"](offsets,offsets,np.full(frags,frag,dtype=np.int64),page_size))
    handler=SimpleNamespace(_canonical_copy_plans=[plans],_scratch_bases_cpu=np.empty(pages,dtype=np.uint64),
                  layer_refs_per_group=[layers],blocks_per_chunk=1,cpu_tensors=tensors,gpu_to_cpu=False)
    device=SimpleNamespace(ptrs=np.concatenate(pointers).astype(np.uint64))
    arrays=[np.empty(pages*refs*frags,dtype=np.int64) for _ in range(3)]
    fn=ns["_fill_canonical_ops" if canonical else "_fill_direct_ops"]
    args=(handler,0,device,0,host_ids,pages,0,*arrays,0)
    expected_src=np.concatenate([(t.ptr+host_ids[:,None]*page_size+np.arange(frags)*frag).reshape(-1) for t in tensors])
    expected_dst=np.concatenate([(p[:,None]+np.arange(frags)*frag).reshape(-1) for p in pointers])
    return fn,args,arrays,(expected_src,expected_dst),pages*refs*frags,total,frag
if hasattr(os,"sched_getaffinity"):
    affinity=os.sched_getaffinity(0);os.sched_setaffinity(0,{min(affinity)})
rows=[]
cases=[(m,refs,frags,c) for m in [128,512,1024,2048,4096] for refs,frags,c in
       [(1,1,False),(32,1,False),(64,1,False),(1,1,True),(32,1,True),(1,32,True),(1,64,True)]]
random.Random(704+a.block).shuffle(cases)
a.output.mkdir(parents=True,exist_ok=False)
(a.output/"source.json").write_text(json.dumps(dict(worker_sha256=hashlib.sha256(a.worker.read_bytes()).hexdigest(),
                                      numpy=np.__version__,affinity=sorted(os.sched_getaffinity(0)),block=a.block)))
with (a.output/"lists.csv").open("x",newline="") as f:
    w=csv.writer(f);w.writerow(["block","trial","MiB","canonical","tensor_refs","fragments_per_ref","entry_bytes","entries","wall_us","thread_us","correct"])
    for mib,refs,frags,c in cases:
        fn,args,arr,expect,n,total,frag=build(mib,refs,frags,c)
        for trial in range(-2,12):
            start=time.perf_counter_ns();cpu=time.thread_time_ns()
            end,byte_count=fn(*args)
            thread=(time.thread_time_ns()-cpu)/1000;wall=(time.perf_counter_ns()-start)/1000
            ok=end==n and byte_count==total and np.array_equal(arr[0],expect[0]) and np.array_equal(arr[1],expect[1]) and np.all(arr[2]==frag)
            if not ok:raise AssertionError((mib,refs,frags,c))
            if trial>=0:w.writerow([a.block,trial,mib,int(c),refs,frags,frag,n,wall,thread,1])
        f.flush()
