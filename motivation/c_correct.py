"""Hybrid checkpoint correctness with trained weights. CPU FP32 reference, including KV and convolution."""
import copy,csv,json,os
from pathlib import Path
import torch
from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration

def state_tensors(cache):
    def unpack(x):
        if isinstance(x,torch.Tensor):return [x]
        if isinstance(x,dict):return [y for k in sorted(x) for y in unpack(x[k])]
        if isinstance(x,(list,tuple)):return [y for v in x for y in unpack(v)]
        return []
    out={}
    for i,layer in enumerate(cache.layers):
        for name in ("keys","values","conv_states","recurrent_states"):
            for j,t in enumerate(unpack(getattr(layer,name,None))):
                if t.numel():out[(i,name,j)]=t
    return out
@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    d=os.environ["GDN_MODEL"]
    model=Qwen3_5ForConditionalGeneration.from_pretrained(d,dtype=torch.float32,local_files_only=True,attn_implementation="eager").eval()
    lm=model.model.language_model
    tok=AutoTokenizer.from_pretrained(d,local_files_only=True)
    src=json.loads(Path("motivation/raw/wiki.json").read_text())
    text=tok(src[0]["text"],return_tensors="pt").input_ids
    root=Path(os.environ["OUT"]);root.mkdir(parents=True,exist_ok=True)
    rows=[]
    for cut in (29,64,95):
        prefix=text[:,:cut]
        checkpoint=lm(input_ids=prefix,use_cache=True).past_key_values
        snapshot=copy.deepcopy(checkpoint)
        inv=state_tensors(snapshot)
        assert {k[1] for k in inv}=={"keys","values","conv_states","recurrent_states"}
        for branch in (0,1):
            after=tok(src[1+branch]["text"],return_tensors="pt").input_ids[:,9:25]
            direct=lm(input_ids=torch.cat([prefix,after],1),use_cache=True)
            gold=model.lm_head(direct.last_hidden_state[:,-16:])
            expected=state_tensors(direct.past_key_values)
            for mode in ("all","no_conv","no_recurrent","no_kv"):
                restored=copy.deepcopy(snapshot)
                for (_,k,_),t in state_tensors(restored).items():
                    if (mode=="no_conv" and k=="conv_states" or mode=="no_recurrent" and k=="recurrent_states" or mode=="no_kv" and k in ("keys","values")):t.zero_()
                res=lm(input_ids=after,past_key_values=restored,use_cache=True)
                scores=model.lm_head(res.last_hidden_state)
                states=state_tensors(res.past_key_values)
                assert set(states)==set(expected)
                def rel(a,b):return float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-10))
                row=dict(prefix=cut,branch=branch,arm=mode,logits_l2=rel(scores,gold),top1_match=int((scores.argmax(-1)==gold.argmax(-1)).sum()),tokens=16)
                for key in ("keys","values","conv_states","recurrent_states"):
                    row[key+"_l2_max"]=max(rel(t,expected[i]) for i,t in states.items() if i[1]==key)
                    row[key+"_saved_bytes"]=sum(t.numel()*t.element_size() for i,t in inv.items() if i[1]==key)
                rows.append(row)
                with (root/"hybrid.csv").open("w",newline="") as f:
                    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print("rows",len(rows),flush=True)
if __name__=="__main__":main()
