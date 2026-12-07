"""Re-schedule only the launch envelope of the installed vLLM BF16 Triton expert kernel."""
import csv,hashlib,importlib,inspect,json,math,random,time
from collections import Counter
import torch

def install(dest,kind,cfg,block):
    return Capture(dest,kind,cfg,block)

class Capture:
    def __init__(self,dest,kind,cfg,block):
        self.dest=dest;self.kind=kind;self.top=cfg['num_experts_per_tok'];self.E=cfg['num_local_experts'];self.block=block
        module=importlib.import_module('vllm.model_executor.layers.fused_moe.fused_moe')
        self.kernel=module.fused_moe_kernel;module.fused_moe_kernel=self
        self.source=hashlib.sha256(inspect.getsource(self.kernel.fn).encode()).hexdigest()
        self.context=None;self.calls=Counter();self.metadata=[];self.snapshots={};self.live=False
    def ready(self):self.live=True;self.context=None
    def set_context(self,work,stage,step,ns):
        self.context=(work,stage,step,tuple(ns.values()))
    def ceiling(self,args,kw):
        em,t=int(args[14]),int(args[15]);bm=kw['BLOCK_SIZE_M']
        if kw['naive_block_assignment'] or t%self.top or t==0:return em
        # Router top-k uses distinct experts per token. At most B routed rows go to any expert.
        e=min(t,self.E)
        blocks=min((t+(bm-1)*e)//bm,e*math.ceil((t//self.top)/bm))
        return min(em,blocks*bm)
    def __getitem__(self,grid):
        def run(*args,**kw):
            em=int(args[14]);limit=self.ceiling(args,kw);bm=kw['BLOCK_SIZE_M'];bn=kw['BLOCK_SIZE_N']
            n,k,t=map(int,(args[12],args[13],args[15]))
            if self.kind in ('tile32','tile128'):
                chosen=int(self.kind[4:]) if t<=32*self.top else bn
                self.calls[em,em,t,bm,chosen,n]+=1
                if chosen!=bn:
                    revised=dict(kw,BLOCK_SIZE_N=chosen)
                    return self.kernel[(math.ceil(em/bm)*math.ceil(n/chosen),)](*args,**revised)
            if self.kind=='cap':
                self.calls[em,limit,t,bm,bn,n]+=1
                if limit<em:
                    copy=list(args);copy[14]=limit
                    return self.kernel[(math.ceil(limit/bm)*math.ceil(n/bn),)](*copy,**kw)
            out=self.kernel[grid](*args,**kw)
            if self.kind!='routes' or not self.live or not self.context:return out
            work,stage,step,counts=self.context
            if work!='independent' or step not in (0,1,5,6):return out
            b=len(counts);tag=(b,stage,step,n,k)
            self.calls[tag]+=1
            if self.calls[tag]>24:return out
            vals=[v.detach().clone() if v is not None else None for v in args[8:11]]
            self.metadata.append((tag,self.calls[tag],t,em,limit,bm,bn,kw['BLOCK_SIZE_K'],vals,kw['naive_block_assignment']))
            sk=(b,stage,n,k)
            if self.calls[tag]==1 and sk not in self.snapshots and (stage=='single-token' or b==1):
                assert args[2] is None and args[11] is None
                copy=[v.clone(memory_format=torch.preserve_format) if isinstance(v,torch.Tensor) and i!=1 else v for i,v in enumerate(args)]
                self.snapshots[sk]=(copy,dict(kw),limit)
            return out
        return run
    @torch.inference_mode()
    def finish(self):
        def save(name,rows):
            if rows:
                with (self.dest/name).open('w',newline='') as f:
                    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
        (self.dest/'moe_meta.json').write_text(json.dumps(dict(source=self.source,calls=sum(self.calls.values()),top=self.top,experts=self.E)))
        if self.kind in ('cap','tile32','tile128'):
            save('grid_changes.csv',[dict(EM=x[0],limit=x[1],T=x[2],BM=x[3],BN=x[4],N=x[5],python_launches=v) for x,v in self.calls.items()]);return
        records=[];timing=[]
        for tag,layer,t,em,lim,bm,bn,bk,(s,e,pad),naive in self.metadata:
            b,stage,step,n,k=tag;p=int(pad.item());ex=e.tolist()[:math.ceil(p/bm)]
            if naive:
                hist=Counter(ex);valid=sum(hist.values())
            else:
                ids=s.tolist()[:p];hist=Counter()
                for i,v in enumerate(ids):
                    if 0<=v<t:hist[ex[i//bm]]+=1
                valid=sum(hist.values())
            assert valid==t and p<=math.ceil(lim/bm)*bm and set(hist)<=set(range(self.E)),(tag,t,p,valid,hist)
            records.append(dict(B=b,stage=stage,step=step,layer_occurrence=layer,N=n,K=k,T=t,EM=em,postpad=p,ceiling=lim,BM=bm,BN=bn,BK=bk,active=len(hist),expert_counts=json.dumps([hist[i] for i in range(self.E)]),naive=int(naive),grid=math.ceil(em/bm)*math.ceil(n/bn),live_ctas=math.ceil(p/bm)*math.ceil(n/bn),useful_flop=2*t*n*k,tile_flop=2*p*math.ceil(n/bn)*bn*math.ceil(k/bk)*bk,unique_weight_bytes=len(hist)*n*k*2))
        assert records and self.snapshots,'no real MoE kernels captured'
        save('routes.csv',records)
        slab=torch.empty(96*2**20,device='cuda',dtype=torch.uint8)
        for (b,stage,n,k),(args,kw,limit) in self.snapshots.items():
            em=args[14];exact=int(args[10].item());bm=kw['BLOCK_SIZE_M'];bn=kw['BLOCK_SIZE_N']
            def issue(bound):
                v=list(args);v[14]=bound
                return self.kernel[(math.ceil(bound/bm)*math.ceil(n/bn),)](*v,**kw)
            bounds={'native':em,'host_free':limit,'oracle':exact}
            gold=None
            for policy,bound in bounds.items():
                args[3].fill_(float('nan'));issue(bound)
                output=args[3].clone()
                if gold is None:gold=output;assert torch.isfinite(gold).all()
                else:torch.testing.assert_close(output,gold,atol=0,rtol=0)
            order=[(mode,policy,i) for mode in ('warm','evicted') for policy in bounds for i in range(12)]
            random.Random(371+b+self.block).shuffle(order)
            for mode,policy,i in order:
                if mode=='evicted':slab.fill_(i)
                else:issue(bounds[policy])
                x,y=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                x.record();issue(bounds[policy]);y.record();y.synchronize()
                timing.append(dict(B=b,stage=stage,N=n,K=k,mode=mode,policy=policy,i=i,us=x.elapsed_time(y)*1000,grid=math.ceil(bounds[policy]/bm)*math.ceil(n/bn)))
        save('expert_events.csv',timing)
