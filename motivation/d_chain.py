"""Qwen2.5-0.5B layer dimensions and real MLP weights. GPU work on frozen synthetic inputs."""
import argparse
import os
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from vllm import _custom_ops as ops
from measure import measure, write
from act_quant import fused_swiglu_quant

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["bf16", "fp8", "norm", "swiglu"])
    parser.add_argument("--tokens", type=int, default=512)
    a = parser.parse_args()
    torch.manual_seed(313)
    weights = load_file(os.path.join(os.environ["MODEL"], "model.safetensors"))
    layer = "model.layers.0."
    def weight(key):
        return weights[layer+key].cuda().to(torch.bfloat16)
    norm = weight("post_attention_layernorm.weight")
    gateup = torch.cat([weight("mlp.gate_proj.weight"), weight("mlp.up_proj.weight")])
    down = weight("mlp.down_proj.weight")
    def quant(x):
        return ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
    qgu, sgu = quant(gateup)
    qd, sd = quant(down)
    def mm(pair, w, scale):
        return ops.cutlass_scaled_mm(pair[0], w.T, pair[1], scale.T.contiguous(), torch.bfloat16)
    def rms(x):
        out = torch.empty_like(x)
        ops.rms_norm(out, x, norm, 1e-6)
        return out
    def sw(x):
        out = torch.empty((*x.shape[:-1], x.shape[-1]//2), device=x.device, dtype=x.dtype)
        torch.ops._C.silu_and_mul(out, x)
        return out
    rows, checks = [], []
    for phase, tokens in ([("profile", a.tokens)] if a.profile else [("decode_b1",1),("decode_b16",16),("prefill_128",128),("prefill_512",512)]):
        x = torch.randn(tokens,896,device="cuda",dtype=torch.bfloat16)
        fused = lambda: ops.rms_norm_dynamic_per_token_quant(x,norm,1e-6,torch.float8_e4m3fn)
        stage1 = fused()
        mid = mm(stage1, qgu, sgu)
        stage2 = quant(sw(mid))
        stage2_fast = fused_swiglu_quant(mid)
        def fast(skip_norm=False,skip_sw=False):
            pair=stage1 if skip_norm else fused()
            z=mm(pair,qgu,sgu)
            return mm(stage2_fast if skip_sw else fused_swiglu_quant(z),qd,sd)
        def mlp8(fuse=True, skip_norm=False, skip_sw=False):
            pair = stage1 if skip_norm else (fused() if fuse else quant(rms(x)))
            z = mm(pair,qgu,sgu)
            return mm(stage2 if skip_sw else quant(sw(z)),qd,sd)
        def mlp16():
            return F.linear(sw(F.linear(rms(x),gateup)),down)
        def eager16():
            y = (x.float() * x.float().square().mean(-1,keepdim=True).add(1e-6).rsqrt()).to(x.dtype)*norm
            u,v = F.linear(y,gateup).chunk(2,-1)
            return F.linear(F.silu(u)*v,down)
        arms = {"bf16_unfused":eager16,"bf16_fused":mlp16,"fp8_separate":lambda:mlp8(False),
                "fp8_fused":mlp8,"fp8_cached_norm":lambda:mlp8(skip_norm=True),
                "fp8_cached_swiglu_quant":lambda:mlp8(skip_sw=True),
                "fp8_both_cached":lambda:mlp8(skip_norm=True,skip_sw=True),
                "fp8_gemm_gateup":lambda:mm(stage1,qgu,sgu),"bf16_gemm_gateup":lambda:F.linear(x,gateup),
                "fp8_gemm_down":lambda:mm(stage2,qd,sd),"bf16_gemm_down":lambda:F.linear(sw_mid,down),
                "rms_quant_fused":fused,"rms_quant_separate":lambda:quant(rms(x)),
                "swiglu_quant":lambda:quant(sw(mid)),"swiglu":lambda:sw(mid),
                "fp8_two_fusions":fast,"fp8_two_fusions_cached":lambda:fast(True,True),
                "swiglu_quant_fused":lambda:fused_swiglu_quant(mid)}
        sw_mid=sw(mid)
        if a.profile:
            op={"bf16":"bf16_gemm_gateup","fp8":"fp8_gemm_gateup","norm":"rms_quant_fused","swiglu":"swiglu_quant_fused"}[a.profile]
            for _ in range(5): arms[op]()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            torch.cuda.nvtx.range_push(op)
            for _ in range(3): arms[op]()
            torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return
        y=mlp8()
        assert torch.equal(fast(),fast(True,True))
        for label,fn in [(i,arms[i]) for i in ["fp8_two_fusions","fp8_both_cached","fp8_cached_norm","fp8_cached_swiglu_quant","fp8_separate","bf16_fused","bf16_unfused"]]:
            other=fn()
            rel=float((y.float()-other.float()).norm()/y.float().norm())
            assert torch.isfinite(other).all() and (rel<0.001 if "cached" in label else rel<0.25),(phase,label,rel)
            checks.append(dict(phase=phase,arm=label,relative_l2_to_fp8_fused=rel))
        rows.extend(dict(phase=phase,**r) for r in measure(arms))
        write("mlp.csv",rows)
        write("checks.csv",checks)

if __name__=="__main__":
    with torch.inference_mode(): run()
