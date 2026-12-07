"""Trace real expert GEMM CTA bodies on captured Decode activations. Never edit the installed kernel."""
import csv,hashlib,importlib,importlib.util,inspect,random,sys
from pathlib import Path
import torch
def install(out):
    mod=importlib.import_module('vllm.model_executor.layers.fused_moe.fused_moe')
    kernel=mod.fused_moe_kernel;src=inspect.getsource(kernel.fn);name='fused_moe_phase2_marks'
    digest=hashlib.sha256(src.encode()).hexdigest();(out/'source_sha256.txt').write_text(digest)
    generated=src.replace('def fused_moe_kernel(','def '+name+'(\n    Trace,',1)
    anchor='    pid = tl.program_id(axis=0)'
    assert generated.count(anchor)==1 and generated.count('        return\n')==2
    clock='tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", constraints="=l,r", args=[pid], dtype=tl.uint64, is_pure=False, pack=1)'
    sm='tl.inline_asm_elementwise("mov.u32 $0, %smid;", constraints="=r,r", args=[pid], dtype=tl.uint32, is_pure=False, pack=1)'
    generated=generated.replace(anchor,anchor+'\n    tl.store(Trace+pid*4,'+clock+')\n    tl.store(Trace+pid*4+2,'+sm+')')
    parts=generated.split('        return\n')
    generated=parts[0]+'        tl.store(Trace+pid*4+3,1)\n        tl.debug_barrier()\n        tl.store(Trace+pid*4+1,'+clock+')\n        return\n'+parts[1]+'        tl.store(Trace+pid*4+3,2)\n        tl.debug_barrier()\n        tl.store(Trace+pid*4+1,'+clock+')\n        return\n'+parts[2]
    generated=generated.rstrip()+'\n    tl.store(Trace+pid*4+3,0)\n    tl.debug_barrier()\n    tl.store(Trace+pid*4+1,'+clock+')\n'
    f=Path('local')/(name+'.py');f.write_text('from vllm.model_executor.layers.fused_moe.fused_moe import *\n'+generated)
    spec=importlib.util.spec_from_file_location(name,f.resolve());local=importlib.util.module_from_spec(spec);sys.modules[name]=local;spec.loader.exec_module(local)
    marked=getattr(local,name);snapshots=[];active=[];timing=[];ctas=[]
    class Capture:
        def __getitem__(self,grid):
            def invoke(*args,**kw):
                ret=kernel[grid](*args,**kw)
                if active and len(snapshots)<2:
                    # Only the BF16 host-pointer path supports safe independent replay here.
                    assert args[2] is None and args[11] is None,'tensor descriptor needs independent storage'
                    clone=[v.clone(memory_format=torch.preserve_format) if isinstance(v,torch.Tensor) and i!=1 else v for i,v in enumerate(args)]
                    snapshots.append((grid,clone,dict(kw),ret))
                return ret
            return invoke
    mod.fused_moe_kernel=Capture()
    def arm(b,l):active[:]=[b,l]
    def measure(b,l):
        active.clear();assert len(snapshots)==2,'two real expert projections were not intercepted'
        for projection,(grid,args,kw,ret) in enumerate(snapshots):
            dims=grid(kw) if callable(grid) else grid;tiles=dims[0]
            mem=torch.zeros((tiles,4),device='cuda',dtype=torch.int64)
            native=lambda:kernel[grid](*args,**kw)
            stamp=lambda:marked[grid](mem,*args,**kw)
            native();gold=args[3].clone();stamp()
            torch.testing.assert_close(args[3],gold,atol=0,rtol=0,equal_nan=True)
            order=[(tag,i) for i in range(16) for tag in ('native','marks')];random.Random(318+b).shuffle(order)
            for tag,i in order:
                x,y=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                x.record();comp=(native if tag=='native' else stamp)();y.record();y.synchronize()
                timing.append(dict(B=b,L=l,proj=projection,method=tag,rep=i,us=1000*x.elapsed_time(y),tiles=tiles,regs=comp.n_regs,shared=comp.metadata.shared,warps=comp.metadata.num_warps,M=kw['BLOCK_SIZE_M'],N=kw['BLOCK_SIZE_N'],K=kw['BLOCK_SIZE_K']))
                if tag=='marks':
                    for j,(s,e,sm,exit_kind) in enumerate(mem.tolist()):
                        assert 0<s<e and 0<=sm<144
                        ctas.append(dict(B=b,proj=projection,rep=i,cta=j,sm=sm,start=s,end=e,exit=exit_kind))
        for file,data in [('cta_timing',timing),('cta_marks',ctas)]:
            with (out/(file+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
        snapshots.clear()
    return arm,measure
