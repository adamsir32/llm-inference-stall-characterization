"""Keep arithmetic and values fixed, change only physical weight addresses across eight GEMMs."""
import argparse
import os
import torch
import torch.nn.functional as F
from vllm import _custom_ops as ops
from safetensors.torch import load_file
from measure import measure,write

@torch.inference_mode()
def run(profile,m,precision,mode):
    torch.manual_seed(802)
    weights=load_file(os.path.join(os.environ["MODEL"],"model.safetensors"))
    prefix="model.layers.0.mlp."
    w=torch.cat([weights[prefix+"gate_proj.weight"],weights[prefix+"up_proj.weight"]]).cuda().bfloat16()
    rows=[]
    for p in ([precision] if profile else ["bf16","fp8"]):
        if p=="fp8":
            weight,sw=ops.scaled_fp8_quant(w,use_per_token_if_dynamic=True)
            sw=sw.T.contiguous()
        else:weight=w
        copies=[weight]+[weight.clone() for _ in range(7)]
        for t in ([m] if profile else [1,16,512]):
            x=torch.randn(t,896,device="cuda",dtype=torch.bfloat16)
            if p=="fp8":
                x,scale=ops.scaled_fp8_quant(x,use_per_token_if_dynamic=True)
                def gem(i):return ops.cutlass_scaled_mm(x,copies[i].T,scale,sw,torch.bfloat16)
            else:
                def gem(i):return F.linear(x,copies[i])
            def loop(hot):
                for i in range(8):z=gem(0 if hot else i)
                return z
            assert torch.equal(loop(True),loop(False))
            if profile:
                for _ in range(5):loop(mode=="hot")
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                gem(0)
                torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop();return
            rows.extend(dict(precision=p,tokens=t,one_weight_bytes=weight.numel()*weight.element_size(),gemms_per_graph=8,**r) for r in measure({"reuse":lambda:loop(True),"rotate8":lambda:loop(False)},reps=30,inner=5))
    write("residency.csv",rows)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--profile",action="store_true");ap.add_argument("--tokens",type=int,default=1)
    ap.add_argument("--precision",default="fp8");ap.add_argument("--mode",choices=["hot","cold"],default="hot")
    a=ap.parse_args();run(a.profile,a.tokens,a.precision,a.mode)
