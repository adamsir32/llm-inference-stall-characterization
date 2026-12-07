"""Isolate scale discovery while preserving the fused activation, bytes written, and quantized output."""
import argparse
import torch
import triton
import triton.language as tl
from measure import measure,write

@triton.jit
def _swq(X,CACHED,Q,S,N:tl.constexpr,TILE:tl.constexpr,KNOWN:tl.constexpr):
    row=tl.program_id(0)
    ix=tl.arange(0,TILE)
    gate=tl.load(X+row*2*N+ix,ix<N,0).to(tl.float32)
    up=tl.load(X+row*2*N+N+ix,ix<N,0).to(tl.float32)
    h=(gate*tl.sigmoid(gate)*up).to(tl.bfloat16).to(tl.float32)
    if KNOWN:scale=tl.load(CACHED+row)
    else:scale=tl.maximum(tl.max(tl.abs(h),axis=0)/448.,1e-12)
    tl.store(Q+row*N+ix,h/scale,ix<N)
    tl.store(S+row,scale)

@torch.inference_mode()
def run(mode):
    torch.manual_seed(1103)
    rows=[];checks=[]
    for m in ([512] if mode else [1,16,128,512]):
        n=4864
        x=torch.randn(m,2*n,device="cuda",dtype=torch.bfloat16)
        q=torch.empty((m,n),device="cuda",dtype=torch.float8_e4m3fn)
        s=torch.empty(m,device="cuda")
        cached=torch.empty_like(s)
        def op(known):
            _swq[(m,)](x,cached,q,s,n,triton.next_power_of_2(n),known,num_warps=8)
        op(False);cached.copy_(s);expected=q.view(torch.uint8).clone();op(True)
        same=torch.equal(q.view(torch.uint8),expected) and torch.equal(s,cached)
        assert same
        if mode:
            for _ in range(8):op(mode=="known")
            torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
            op(mode=="known");torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop()
            return
        rows.extend(dict(tokens=m,**r) for r in measure({"discover":lambda:op(False),"known":lambda:op(True)},reps=45,inner=30))
        checks.append(dict(tokens=m,identical_fp8_and_scale=same))
    write("reduction.csv",rows);write("checks.csv",checks)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--profile",choices=["known","discover"])
    run(p.parse_args().profile)
