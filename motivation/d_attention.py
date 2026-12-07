"""Matched BF16 GQA. Decode attends to the entire prefix, prefill uses a causal mask."""
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from vllm import _custom_ops
from measure import measure,write

@torch.inference_mode()
def run():
    torch.manual_seed(615)
    rows=[];checks=[]
    for phase,b,t,l in [("prefill_128",1,128,128),("prefill_512",1,512,512),("decode_b1",1,1,1024),("decode_b16",16,1,1024)]:
        q,k,v=[torch.randn(b,h,s,64,device="cuda",dtype=torch.bfloat16) for h,s in [(14,t),(2,l),(2,l)]]
        c,s=torch.arange(l,device="cuda")[:,None]*torch.pow(1e6,-torch.arange(0,64,2,device="cuda")/64)[None,:],None
        cache=torch.cat((c.cos(),c.sin()),-1).bfloat16()
        cos,sin=cache.chunk(2,-1)
        def rotate(x):
            angle=cos[l-x.shape[-2]:]; sine=sin[l-x.shape[-2]:]
            a,b=x.chunk(2,-1)
            return torch.cat([a*angle-b*sine,b*angle+a*sine],-1)
        def rope_pair():
            return rotate(q), rotate(k[:,:,-t:])
        pos=torch.arange(l-t,l,device="cuda").repeat(b)
        qr=q.transpose(1,2).reshape(b*t,-1).contiguous()
        kr=k[:,:,-t:].transpose(1,2).reshape(b*t,-1).contiguous()
        def rope_vllm():
            a,bk=qr.clone(),kr.clone()
            torch.ops._C.rotary_embedding(pos,a,bk,64,cache,True)
            return a,bk
        qrot=rotate(q)
        krot=rotate(k)
        kk=krot.repeat_interleave(7,dim=1); vv=v.repeat_interleave(7,dim=1)
        mask=torch.triu(torch.ones(t,l,device="cuda",dtype=torch.bool),1) if t>1 else None
        def scores():
            s=(qrot@kk.transpose(-1,-2))*.125
            return s.masked_fill(mask,float("-inf")) if mask is not None else s
        sc=scores()
        def plain():
            return torch.softmax(scores(),-1,dtype=torch.float32).to(v.dtype)@vv
        def flash():
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return F.scaled_dot_product_attention(qrot,krot,v,is_causal=t>1,enable_gqa=True)
        ref=plain()
        err=float((ref.float()-flash().float()).norm()/ref.float().norm())
        rq,rk=rope_pair();vq,vk=rope_vllm()
        re=float((rq.transpose(1,2).reshape_as(vq).float()-vq.float()).norm()/vq.float().norm())
        ke=float((rk.transpose(1,2).reshape_as(vk).float()-vk.float()).norm()/vk.float().norm())
        assert max(err,re,ke)<.02,(err,re,ke)
        checks.append(dict(phase=phase,attention_l2=err,rope_q_l2=re,rope_k_l2=ke))
        arms={"attention_unfused":plain,"attention_flash":flash,"softmax_only":lambda:sc.softmax(-1,dtype=torch.float32).to(v.dtype),"rope_unfused":rope_pair,"rope_vllm_including_clone":rope_vllm}
        rows.extend(dict(phase=phase,**r) for r in measure(arms))
    write("attention.csv",rows);write("checks.csv",checks)
if __name__=="__main__":run()
