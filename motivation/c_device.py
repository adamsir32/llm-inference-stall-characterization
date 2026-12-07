"""Qwen3.5-0.8B text-config state geometry. vLLM's FLA chunk and recurrent operators."""
import argparse
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule as chunk
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import fused_recurrent_gated_delta_rule as recurrent
from measure import measure,write
from gdn_replay import replay_once

@triton.jit
def _copy(X,Y,N:tl.constexpr,TILE:tl.constexpr):
    i=tl.program_id(0)*TILE+tl.arange(0,TILE)
    tl.store(Y+i,tl.load(X+i,i<N,other=0),i<N)

def full_copy(x,y):
    _copy[(triton.cdiv(x.numel(),512),)](x,y,x.numel(),512,num_warps=4)

@torch.inference_mode()
def run(profile):
    torch.manual_seed(22)
    n=18*(16*128*128*4+3*6144*2)
    a=torch.randn(8,n//4,device="cuda")
    b=torch.zeros_like(a)
    if profile:
        for i in range(8):full_copy(a[i],b[i])
        torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
        full_copy(a[0],b[0]);torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop()
        return
    host=torch.empty(n//4,pin_memory=True)
    def cold():
        for i in range(8):full_copy(a[i],b[i])
    def hot():
        for _ in range(8):full_copy(a[0],b[0])
    transfers=measure({"device_hot_x8":hot,"device_cold_x8":cold,
        "save_D2H":lambda:host.copy_(a[0],non_blocking=True),
        "restore_H2D":lambda:b[0].copy_(host,non_blocking=True),
        "save_D2D":lambda:b[0].copy_(a[0]),"restore_D2D":lambda:a[1].copy_(b[0])},inner=4)
    write("copies.csv",[dict(bytes_per_copy=n,copies_per_replay=8 if "x8" in r["arm"] else 1,**r) for r in transfers])
    q,k,v=[torch.randn(1,1024,16,128,device="cuda",dtype=torch.bfloat16) for _ in range(3)]
    k=F.normalize(k.float(),dim=-1).bfloat16()
    g=-torch.rand(1,1024,16,device="cuda")*.2
    beta=torch.rand_like(g).bfloat16()
    h=torch.zeros(1,16,128,128,device="cuda")
    inputs=[q,k,v,g,beta]
    def ck(start,end,state):
        return chunk(*(x[:,start:end].contiguous() for x in inputs),initial_state=state,output_final_state=True)
    rows=[];checks=[]
    for t in (16,64,256,1024):
        cut=t//2
        out,gold=ck(0,t,h)
        _,snap=ck(0,cut,h)
        restored=snap.clone()
        o,ht=ck(cut,t,restored)
        re=float((ht.float()-gold.float()).norm()/gold.float().norm())
        oe=float((o.float()-out[:,cut:].float()).norm()/out[:,cut:].float().norm())
        assert max(re,oe)<.035,(t,re,oe)
        checks.append(dict(tokens=t,fork=cut,state_l2=re,output_l2=oe))
        # In-place recurrent op uses a valid slot (>0); reset from checkpoint in graph.
        buf=torch.zeros(2,16,128,128,device="cuda")
        idx=torch.ones((1,t-cut),dtype=torch.int32,device="cuda")
        def replay():
            buf[1].copy_(snap[0])
            return recurrent(*(x[:,cut:t].contiguous() for x in inputs),initial_state=buf,ssm_state_indices=idx)
        ro,_=replay()
        re2=float((buf[1]-gold[0]).norm()/gold.norm())
        oe2=float((ro.float()-out[:,cut:t].float()).norm()/out[:,cut:t].float().norm())
        assert max(re2,oe2)<.06,(t,re2,oe2)
        checks[-1].update(recurrent_state_l2=re2,recurrent_output_l2=oe2)
        def final_write():
            return replay_once(*(x[:,cut:t].contiguous() for x in inputs),snap)
        fo,fh=final_write()
        fe=float((fh.float()-gold.float()).norm()/gold.float().norm())
        foe=float((fo.float()-out[:,cut:t].float()).norm()/out[:,cut:t].float().norm())
        assert max(fe,foe)<.06,(t,fe,foe)
        checks[-1].update(replay_once_state_l2=fe,replay_once_output_l2=foe)
        arms={"full_chunk":lambda:ck(0,t,h),"resumed_chunk":lambda:ck(cut,t,snap),"resumed_recurrent_plus_restore":replay,"replay_final_write":final_write,"one_layer_restore":lambda:restored.copy_(snap)}
        rows.extend(dict(tokens=t,fork=cut,**r) for r in measure(arms,reps=25,inner=5))
        write("gdn.csv",rows);write("checks.csv",checks)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--profile-copy",action="store_true")
    run(p.parse_args().profile_copy)
