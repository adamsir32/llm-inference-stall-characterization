"""Isolated Llama layer operators with CUDA-event overlap, graph replay, and matched copy controls."""
import csv
import ctypes
import json
import os
from pathlib import Path
import random
import sys
import torch
import torch.nn.functional as F
from safetensors import safe_open
from vllm import _custom_ops as ops

rep=int(sys.argv[1]); out=Path(sys.argv[2])
focused=len(sys.argv)>3 and sys.argv[3]=="focus"
torch.manual_seed(438)
model=Path(os.environ.get("LLAMA","/data/zhiyuan/llama-3.1-8b"))
weight_map=json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
def weight(name,slice_=None):
    with safe_open(model/weight_map[name],framework="pt") as f:
        t=f.get_tensor(name) if slice_ is None else f.get_slice(name)[slice_]
        return t.cuda().contiguous()
base="model.layers.0."
emb=weight("model.embed_tokens.weight",slice(0,512))
w=torch.cat([weight(base+"self_attn."+n+"_proj.weight") for n in ("q","k","v")])
norm=weight(base+"input_layernorm.weight")
x=emb[:128]; small=emb[:8]
y=F.linear(x,w); yd=F.linear(small,w)
q,k,v=y.split([4096,1024,1024],-1)
def heads(t,h):return t.reshape(-1,h,128)
q,k,v=(heads(q,32),heads(k,8),heads(v,8))
# SDPA uses GQA expansion outside the measured region; decode attends to 4K keys.
def bh(t):return t.transpose(0,1)[None].contiguous()
pq,pk,pv=bh(q),bh(k.repeat_interleave(4,1)),bh(v.repeat_interleave(4,1))
dq=pq[:,:,:1,:].expand(8,-1,-1,-1).contiguous()
dk=pk.repeat(8,1,32,1);dv=pv.repeat(8,1,32,1)
kc=torch.zeros(512,16,8,128,dtype=x.dtype,device="cuda");vc=torch.zeros_like(kc)
slot=torch.arange(128,dtype=torch.long,device="cuda");scale=torch.ones((),device="cuda")
yn=torch.empty_like(x)
def update():ops.reshape_and_cache_flash(k,v,kc,vc,slot,"auto",scale,scale)
def rms():ops.rms_norm(yn,x,norm,1e-5)
def ew():return torch.nn.functional.silu(x)
def pamp():return F.scaled_dot_product_attention(pq,pk,pv,is_causal=True)
def damp():return F.scaled_dot_product_attention(dq,dk,dv)
cases={"prefill_qkv":lambda:torch.mm(x,w.T,out=y),"decode_qkv":lambda:torch.mm(small,w.T,out=yd),
       "prefill_sdpa":pamp,"decode_sdpa":damp,"kv_update":update,"rmsnorm":rms,"silu":ew}
total=256*2**20
host=torch.empty(total,dtype=torch.uint8,pin_memory=True);device=torch.empty_like(host,device="cuda")
lib=ctypes.CDLL(str(Path("private/bin/copystream.so").resolve()))
copy=lib.transfer
copy.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
comp=torch.cuda.Stream();dma=torch.cuda.Stream()
modes=[("alone",0,0,total),("h2d",0,0,total),("d2h",1,0,total),("h2d_128k",0,0,128*1024),
       ("h2d_sm8",0,8,total),("h2d_sm114",0,114,total),("d2h_sm8",1,8,total)]
with out.open("x",newline="") as f:
    writer=csv.writer(f);writer.writerow(["rep","op","mode","trial","op_ms","copy_ms","overlap_ms","copies","graph_ops","correct"])
    for name,fn in cases.items():
        gold=fn();gold=gold.clone() if gold is not None else None
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph();n=64 if focused else 8
        with torch.cuda.graph(graph,stream=comp):
            for _ in range(n):result=fn()
        order=[(mode,i,idle) for mode in modes for i in range(4) for idle in ([False] if mode[0]=="alone" else [False,True])]
        random.Random(400+rep).shuffle(order)
        for (mode,d2h,blocks,frag),trial,idle in order:
            if focused and (trial>1 or mode not in ("alone","h2d","d2h","h2d_sm114")):continue
            host.fill_(0 if d2h else 41);device.fill_(41 if d2h else 0);torch.cuda.synchronize()
            anchor,a,b,c,d=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
            if focused:
                torch.cuda.nvtx.range_push(f"kv-op/{name}/{mode}/{trial}/{int(idle)}")
            # A short common device-side delay allows both streams to be submitted.
            # It is outside every timed event interval and the overlap is measured.
            torch.cuda._sleep(4_000_000)
            anchor.record();comp.wait_event(anchor);dma.wait_event(anchor)
            # Submit compute first to avoid serializing on a shared launch dependency.
            if not idle:
                with torch.cuda.stream(comp):
                    a.record();graph.replay();b.record()
            if mode!="alone":
                with torch.cuda.stream(dma):
                    c.record()
                    rc=copy(device.data_ptr(),host.data_ptr(),total,frag,d2h,blocks,dma.cuda_stream)
                    if rc:raise RuntimeError(f"copy returned CUDA error {rc}")
                    d.record()
            torch.cuda.synchronize()
            if focused:torch.cuda.nvtx.range_pop()
            op_ms=0 if idle else a.elapsed_time(b);copy_ms=0 if mode=="alone" else c.elapsed_time(d)
            overlap=0 if idle or not copy_ms else max(0,min(anchor.elapsed_time(b),anchor.elapsed_time(d))-max(anchor.elapsed_time(a),anchor.elapsed_time(c)))
            ok=True if idle or gold is None else torch.equal(result,gold)
            if mode!="alone":ok=ok and bool((host if d2h else device).eq(41).all().item())
            if name=="kv_update" and not idle:ok=ok and torch.equal(kc.flatten(0,1)[:128],k) and torch.equal(vc.flatten(0,1)[:128],v)
            if name=="rmsnorm" and not idle:ok=ok and torch.allclose(yn.float(),F.rms_norm(x.float(),(4096,),norm.float(),1e-5),atol=.003,rtol=.012)
            writer.writerow([rep,name,mode+("_copy_only" if idle else ""),trial,op_ms,copy_ms,overlap,0 if mode=="alone" else total//frag,0 if idle else n,int(ok)])
            f.flush()
            if not ok:raise ValueError((name,mode,"correctness"))
