"""Reconstruct a GDN state from a checkpoint and projected inputs, write the final state once."""
import torch
import triton
import triton.language as tl

@triton.jit
def _apply(Q,K,V,G,B,S,O,U,T:tl.constexpr,H:tl.constexpr,D:tl.constexpr,R:tl.constexpr):
    h=tl.program_id(0)
    v=tl.program_id(1)*R+tl.arange(0,R)
    k=tl.arange(0,D)
    addr=(h*D+v[:,None])*D+k[None,:]
    state=tl.load(S+addr).to(tl.float32)
    for t in range(T):
        base=(t*H+h)*D
        key=tl.load(K+base+k).to(tl.float32)
        val=tl.load(V+base+v).to(tl.float32)
        state*=tl.exp(tl.load(G+t*H+h).to(tl.float32))
        correction=(val-tl.sum(state*key[None,:],axis=1))*tl.load(B+t*H+h).to(tl.float32)
        state+=correction[:,None]*key[None,:]
        query=tl.load(Q+base+k).to(tl.float32)*(D**-.5)
        tl.store(O+base+v,tl.sum(state*query[None,:],axis=1))
    tl.store(U+addr,state)

def replay_once(q,k,v,g,beta,state):
    _,t,h,d=q.shape
    out=torch.empty_like(v)
    final=torch.empty_like(state)
    _apply[(h,d//16)](q,k,v,g,beta,state,out,final,t,h,d,16,num_warps=4)
    return out,final
