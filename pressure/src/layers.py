"""Full 32-layer BF16 decode consuming real model-produced prefix K/V. Single-GPU diagnostic outside vLLM."""
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache

rep=int(sys.argv[1]);out=Path(sys.argv[2])
model=os.getenv("LLAMA","/data/zhiyuan/llama-3.1-8b")
torch.set_num_threads(1)
tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
llm=AutoModelForCausalLM.from_pretrained(model,torch_dtype=torch.bfloat16,local_files_only=True).eval().to("cuda")
layers=llm.model.layers
db=sqlite3.connect("file:"+str(next(Path.cwd().parent.glob("h100_fine_grained_agent_*/agents/hotpot.sqlite")))+"?mode=ro",uri=True)
tokens=[tok.bos_token_id]
for title,body in db.execute("select title,body from wiki order by rowid limit 600"):
    tokens.extend(tok.encode(title+"\n"+body+"\n",add_special_tokens=False))
    if len(tokens)>17000:break
def event():return torch.cuda.Event(enable_timing=True)
def singles(cache):
    if hasattr(cache,"layers"):return [(l.keys,l.values) for l in cache.layers]
    return [(k,v) for k,v in cache]
def cache_of(keys):
    c=DynamicCache(config=llm.config)
    if len(c.layers)!=len(keys):raise ValueError("unexpected cache layer count")
    for layer,(k,v) in zip(c.layers,keys):
        if type(layer).__name__!="DynamicLayer":raise ValueError(type(layer).__name__)
        layer.lazy_initialization(k,v)
        # update() concatenates into a different allocation before DMA. Bind the actual destination.
        layer.keys=k
        layer.values=v
        if layer.keys.data_ptr()!=k.data_ptr() or layer.get_seq_length()!=k.shape[-2]:
            raise ValueError("KV storage binding")
    return c
def elapsed(e,a):return a.elapsed_time(e)
def token(x):return int(x.logits[0,-1].argmax().item())
kwargs={"logits_to_keep":1} if "logits_to_keep" in inspect.signature(llm.forward).parameters else {}
with torch.inference_mode(),out.open("w") as sink:
    for length in (2048,8192,16384):
        ids=torch.tensor([tokens[:length]],device="cuda")
        pre=llm(ids,use_cache=True,**kwargs)
        k0=singles(pre.past_key_values)
        nextid=torch.tensor([[token(pre)]],device="cuda")
        ref=llm(nextid,past_key_values=cache_of(k0),use_cache=True,**kwargs).logits[0,-1].clone()
        shape=tuple(k0[0][0].shape);assert shape==(1,8,length,128)
        host=torch.empty((len(layers),2,*shape),dtype=torch.bfloat16,pin_memory=True)
        for i,(key,value) in enumerate(k0):
            host[i,0].copy_(key);host[i,1].copy_(value)
        device=torch.empty_like(host,device="cuda")
        chunkview=host.reshape(32,2,8,length//16,16,128)
        page=chunkview.permute(3,0,1,2,4,5).contiguous().pin_memory()
        paged=torch.empty_like(page,device="cuda")
        stream=torch.cuda.Stream();main=torch.cuda.current_stream()
        cases=[("resident",32),("layers",1),("layers",4),("layers",8),("layers",32),("separate",1),("page_major",32)]
        random.Random(471+rep).shuffle(cases)
        for layout,group in cases:
            for sample in range(4):
                device.zero_();paged.zero_()
                if layout=="resident":device.copy_(host)
                target=cache_of([(device[i,0],device[i,1]) for i in range(32)])
                anchor=event();done=event();first=event();ready={};starts=[];ends=[]
                calls=0;hooks=[]
                torch.cuda.synchronize()
                t0=time.monotonic_ns();cpu0=time.thread_time_ns();anchor.record(main);stream.wait_event(anchor)
                if layout!="resident":
                    with torch.cuda.stream(stream):
                        for i in range(0,32,group):
                            begin=event();end=event();begin.record()
                            if layout=="page_major":
                                paged.copy_(page,non_blocking=True);calls+=1
                                device.view(32,2,8,length//16,16,128).copy_(paged.permute(1,2,3,0,4,5))
                            elif layout=="separate":
                                for z in range(2):device[i,z].copy_(host[i,z],non_blocking=True);calls+=1
                            else:device[i:i+group].copy_(host[i:i+group],non_blocking=True);calls+=1
                            end.record();starts.append(begin);ends.append(end)
                            for j in range(i,i+group):ready[j]=end
                for i,layer in enumerate(layers):
                    def hook(mod,args,i=i):
                        if i in ready:main.wait_event(ready[i])
                        if i==0:first.record(main)
                    hooks.append(layer.register_forward_pre_hook(hook))
                try:val=llm(nextid,past_key_values=target,use_cache=True,**kwargs).logits[0,-1]
                finally:
                    for hook in hooks:hook.remove()
                done.record();producer=(time.thread_time_ns()-cpu0)/1e6;done.synchronize();wall=(time.monotonic_ns()-t0)/1e6
                delta=float((val-ref).abs().max());ok=torch.equal(val,ref)
                if not ok:raise RuntimeError(f"logit mismatch {layout} {delta}")
                if sample==0:
                    for i in range(32):
                        if not (torch.equal(device[i,0],k0[i][0]) and torch.equal(device[i,1],k0[i][1])):raise RuntimeError("KV mismatch")
                row=dict(rep=rep,length=length,layout=layout,group=group,sample=sample,bytes=host.numel()*host.element_size() if calls else 0,
                         calls=calls,wall_ms=wall,cpu_ms=producer,first_ms=anchor.elapsed_time(first),end_ms=anchor.elapsed_time(done),
                         groups=[[anchor.elapsed_time(a),anchor.elapsed_time(b)] for a,b in zip(starts,ends)],
                         token=token(type("Output",(),{"logits":val[None,None,:]})()),input_sha=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
                         all_logits_equal=bool(ok),full_kv_checked=sample==0,maxdiff=delta)
                sink.write(json.dumps(row)+"\n");sink.flush()
        del pre,k0,host,page,paged,device,target,ref
