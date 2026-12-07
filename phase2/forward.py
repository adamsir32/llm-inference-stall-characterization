"""Compare the actual callable captured by the full model graph with replay on identical frozen buffers."""
import csv,random,torch
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager,ModelCudaGraphManager,CUDAGraphMode

def install(out):
    saved={};target=[];rows=[]
    capture=CudaGraphManager.capture;run=ModelCudaGraphManager.run_fullgraph
    def intercept(self,create_forward_fn,*args,**kwargs):
        def factory(desc,*args,**kw):
            fn=create_forward_fn(desc,*args,**kw)
            if desc.cg_mode==CUDAGraphMode.FULL and not kw.get('warmup',True):saved[id(self),desc]=fn
            return fn
        return capture(self,factory,*args,**kwargs)
    CudaGraphManager.capture=intercept
    @torch.inference_mode()
    def observe(mgr,desc):
        real=run(mgr,desc)
        if target and desc.num_tokens==target[0] and (id(mgr),desc) in saved:
            b,l=target;target.clear();fn=saved[id(mgr),desc]
            gold=mgr.hidden_states[:b].clone()
            def frozen():fn(CUDAGraphMode.NONE)
            def replay():mgr.graphs[desc].replay()
            frozen();u=mgr.hidden_states[:b].clone();replay();v=mgr.hidden_states[:b].clone()
            err=float((u.float()-v.float()).norm()/u.float().norm().clamp_min(1e-10))
            live_err=float((gold.float()-v.float()).norm()/gold.float().norm().clamp_min(1e-10))
            assert torch.isfinite(u).all() and torch.isfinite(v).all() and err<.02 and live_err<.02,(err,live_err)
            arms=[(name,i) for i in range(12) for name in ['forward','replay']]
            random.Random(b+l).shuffle(arms)
            for name,i in arms:
                beg,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                beg.record();(frozen if name=='forward' else replay)();end.record();end.synchronize()
                rows.append(dict(B=b,L=l,variant=name,rep=i,ms=beg.elapsed_time(end),relative_error=err,live_error=live_err))
            replay()
            with (out/'forward.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        return real
    ModelCudaGraphManager.run_fullgraph=observe
    def arm(batch,length):target[:]=[batch,length]
    return arm
