"""Random storage faults in one real Qwen projection. CPU numerical sensitivity only."""
import csv
import hashlib
import json
import os
import random
import struct
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT=Path(os.environ["OUT"])
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(3)
LEVEL=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.])
CODE=torch.cat([LEVEL,-LEVEL])
NV=torch.arange(128,dtype=torch.uint8).view(torch.float8_e4m3fn).float()
MX=torch.exp2(torch.arange(256,dtype=torch.float64)-127)
MX[-1]=float("nan")

def quant(t,fmt):
    n=32 if fmt=="mx" else 16
    x=t.float().reshape(*t.shape[:-1],-1,n)
    peak=x.abs().amax(-1)
    if fmt=="mx":
        s=(torch.floor(torch.log2(peak.clamp_min(1e-38)))-2+127).clamp(0,254).byte()
        gv=1.
        lookup=MX
    else:
        gv=float(peak.max())/(448*6)
        s=(peak/(6*gv)).clamp(0,448).to(torch.float8_e4m3fn).view(torch.uint8)
        lookup=NV
    scales=lookup[s.long()].float()*gv
    val=x/scales.unsqueeze(-1).clamp_min(1e-38)
    mids=(LEVEL[1:]+LEVEL[:-1])/2
    idx=torch.bucketize(val.abs().contiguous(),mids)
    for i in (1,3,5):
        idx+=((val.abs()==mids[i]) & (idx==i)).long()
    codes=(idx+8*val.signbit()).byte()
    rec=(CODE[codes.long()]*scales[...,None]).reshape_as(t)
    return codes,s,gv,lookup,rec

@torch.inference_mode()
def run():
    modeldir=os.environ["MODEL"]
    mdl=AutoModelForCausalLM.from_pretrained(modeldir,dtype=torch.float32,local_files_only=True).eval()
    tok=AutoTokenizer.from_pretrained(modeldir,local_files_only=True)
    norm=mdl.model.norm
    weight=mdl.model.layers[-1].mlp.down_proj.weight
    head=mdl.get_output_embeddings().weight
    docs=json.loads(Path("motivation/raw/wiki.json").read_text())
    a_rows=[];h_rows=[];targets=[]
    captured={}
    def hook_a(m,args):captured["a"]=args[0].detach()
    def hook_h(m,args):captured["h"]=args[0].detach()
    ha=mdl.model.layers[-1].mlp.down_proj.register_forward_pre_hook(hook_a)
    hh=norm.register_forward_pre_hook(hook_h)
    for doc in docs:
        ids=tok(doc["text"],return_tensors="pt",add_special_tokens=False).input_ids[:,:128]
        mdl.model(input_ids=ids,use_cache=False)
        pos=torch.linspace(9,ids.shape[1]-2,4).long()
        a_rows.append(captured["a"][0,pos])
        h_rows.append(captured["h"][0,pos])
        targets.append(ids[0,pos+1])
    ha.remove();hh.remove()
    a,h,y=map(torch.cat,[a_rows,h_rows,targets])
    orig=norm(h)@head.T
    residual=h-a@weight.T
    meta={"shape":list(weight.shape),"layer":len(mdl.model.layers)-1,"tokens":len(y),"fp32_clean_accuracy":float((orig.argmax(-1)==y).float().mean()),"clean":{},"direct_gemm_checks":[]}
    rows=[]
    for fmt in ("mx","nv"):
        wc,ws,wg,tab,wr=quant(weight,fmt)
        ac,ass,ag,_,ar=quant(a,fmt)
        base=ar@wr.T
        clean=residual+base
        logits=norm(clean)@head.T
        base_log=logits.log_softmax(-1)
        meta["clean"][fmt]={"accuracy":float((logits.argmax(-1)==y).float().mean()),"nll":float(-base_log[torch.arange(len(y)),y].mean()),"w_global":wg,"a_global":ag,"vs_unquant_projection_l2":float((base-(a@weight.T)).norm()/(a@weight.T).norm())}
        for side in ("weight","activation"):
            codes,scales,global_scale=(wc,ws,wg) if side=="weight" else (ac,ass,ag)
            n=codes.shape[-1]
            fields={"data":list(range(4)),"scale_exp":list(range(8)) if fmt=="mx" else list(range(3,7))}
            if fmt=="nv":
                fields.update(scale_mant=list(range(3)),tensor_exp=list(range(23,31)),tensor_mant=list(range(23)))
            total_nonzero=int((codes%8!=0).sum())
            for bits in (1,2):
                for field,allowed in fields.items():
                    for trial in range(384):
                        # Same document, tensor row and K block across fields under an equal flip budget.
                        rng=random.Random(170009+trial+1000*bits)
                        doc=rng.randrange(len(docs))
                        pos=torch.arange(doc*4,doc*4+4)
                        rr=rng.randrange(weight.shape[0]) if side=="weight" else doc*4+rng.randrange(4)
                        block=rng.randrange(codes.shape[1])
                        before=codes[rr,block].clone()
                        old_scale=int(scales[rr,block])
                        new_scale=old_scale
                        tensor_fault=field.startswith("tensor_")
                        altered_global=global_scale
                        after=before.clone()
                        if field=="data":
                            flips=rng.sample(range(n*4),bits)
                            for bit in flips: after[bit//4]^=1<<(bit%4)
                        elif tensor_fault:
                            old_scale=struct.unpack("<I",struct.pack("<f",global_scale))[0]
                            new_scale=old_scale
                            flips=rng.sample(allowed,bits)
                            for bit in flips:new_scale^=1<<bit
                            altered_global=struct.unpack("<f",struct.pack("<I",new_scale))[0]
                        else:
                            flips=rng.sample(allowed,bits)
                            for bit in flips: new_scale^=1<<bit
                        delta=torch.zeros(n,dtype=torch.float64) if tensor_fault else (CODE[after.long()].double()*tab[new_scale].double()-CODE[before.long()].double()*tab[old_scale].double())*global_scale
                        dh=torch.zeros((4,weight.shape[0]),dtype=torch.float64)
                        sl=slice(block*n,(block+1)*n)
                        if tensor_fault:dh=base[pos].double()*(altered_global/global_scale-1)
                        elif side=="weight": dh[:,rr]=ar[pos,sl].double()@delta
                        else: dh[rr-doc*4]=wr[:,sl].double()@delta
                        if trial<2 and not tensor_fault and torch.isfinite(delta).all():
                            direct_w=wr.clone()
                            direct_a=ar[pos].clone()
                            updated=(CODE[after.long()].double()*tab[new_scale].double()*global_scale).float()
                            if side=="weight": direct_w[rr,sl]=updated
                            else: direct_a[rr-doc*4,sl]=updated
                            direct=direct_a@direct_w.T
                            modeled=base[pos]+dh.float()
                            err=float((direct.double()-modeled.double()).norm()/direct.double().norm())
                            assert err<2e-5,(fmt,side,bits,field,trial,err)
                            meta["direct_gemm_checks"].append(dict(format=fmt,side=side,bits=bits,field=field,trial=trial,relative_l2=err))
                        # FP32 matmul/accumulation and RMSNorm modeled explicitly, including overflow.
                        corrupted=clean[pos]+dh.float()
                        predictions=norm(corrupted)@head.T
                        valid=torch.isfinite(predictions).all(-1)
                        ok=bool(valid.all())
                        gold=logits[pos]
                        pred=predictions.argmax(-1)
                        ref=gold.argmax(-1)
                        rel=float(dh.norm()/base[pos].double().norm())
                        outliers=float((dh.abs()>base[pos].double().square().mean().sqrt()*3).double().mean())
                        changed=(total_nonzero if np.isfinite(altered_global) else codes.numel()) if tensor_fault else int(((delta!=0)|~torch.isfinite(delta)).sum())
                        kl=float((base_log[pos].exp()*(base_log[pos]-predictions.log_softmax(-1))).sum(-1).mean()) if ok else None
                        acc=float(((pred==y[pos]) & valid).float().mean())
                        rows.append(dict(format=fmt,side=side,field=field,bits=bits,trial=trial,doc=docs[doc]["id"],row=rr,block=block,flips="|".join(map(str,flips)),scale_before=old_scale,scale_after=new_scale,changed_values=changed,
                                         relative_l2=rel,outlier_frac=outliers,nonfinite_tokens=int((~valid).sum()),top1_changes=int(((pred!=ref)|~valid).sum()),accuracy=acc,clean_accuracy=float((ref==y[pos]).float().mean()),kl=kl,severe=int(not ok or rel>=0.1),
                                         detect_scale_parity=int(not tensor_fault and field!="data" and bits%2==1),detect_block_parity=int(not tensor_fault and bits%2==1)))
                with (OUT/"faults.csv").open("w",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
                (OUT/"baseline.json").write_text(json.dumps(meta,indent=2))
    print(len(rows),meta,flush=True)
if __name__=="__main__":run()
