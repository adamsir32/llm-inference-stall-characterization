"""One row per CTA, matched BF16 intermediate and per-token E4M3 scaling."""
import torch
import triton
import triton.language as tl

@triton.jit
def _swq(X, Y, S, N:tl.constexpr, TILE:tl.constexpr):
    row=tl.program_id(0)
    idx=tl.arange(0,TILE)
    gate=tl.load(X+row*2*N+idx,idx<N,other=0).to(tl.float32)
    up=tl.load(X+row*2*N+N+idx,idx<N,other=0).to(tl.float32)
    h=(gate*tl.sigmoid(gate)*up).to(tl.bfloat16).to(tl.float32)
    scale=tl.maximum(tl.max(tl.abs(h),axis=0)/448.,1e-12)
    tl.store(S+row,scale)
    tl.store(Y+row*N+idx,h/scale,idx<N)

def fused_swiglu_quant(x):
    m,n=x.shape
    n//=2
    out=torch.empty((m,n),device=x.device,dtype=torch.float8_e4m3fn)
    scale=torch.empty((m,1),device=x.device,dtype=torch.float32)
    _swq[(m,)](x,out,scale,n,triton.next_power_of_2(n),num_warps=8)
    return out,scale
