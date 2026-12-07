"""Read CUDA graph topology at PyTorch's capture-end hook, before the template is freed."""
import csv,ctypes as ct,os
from pathlib import Path
import torch

def enable(out):
    collector=ct.CDLL(str(Path('local/collector.so').resolve()));collector.track_clones(os.fsencode(str(out)))
    drv=ct.CDLL('libcuda.so.1');cupti=None
    for lib in ('libcupti.so.12','libcupti.so.13','libcupti.so'):
        try:cupti=ct.CDLL(lib);break
        except OSError:pass
    if cupti is None:raise RuntimeError('libcupti unavailable')
    ptr=ct.c_void_p
    def call(fn,*args):
        rc=fn(*args)
        if rc:raise RuntimeError(f'{fn.__name__}: {rc}')
    def idof(fn,obj,T):
        val=T();call(fn,ptr(obj),ct.byref(val));return val.value
    def emit(name,fieldnames,values):
        p=out/(name+'.csv');has=p.exists()
        with p.open('a',newline='') as stream:
            w=csv.writer(stream)
            if not has:w.writerow(fieldnames)
            w.writerows(values)
    def capture(g):
        h=ptr(g.raw_cuda_graph());gid=idof(cupti.cuptiGetGraphId,h.value,ct.c_uint)
        count=ct.c_size_t();call(drv.cuGraphGetNodes,h,None,ct.byref(count))
        nodes=(ptr*count.value)();call(drv.cuGraphGetNodes,h,nodes,ct.byref(count))
        ids={n:idof(cupti.cuptiGetGraphNodeId,n,ct.c_uint64) for n in nodes}
        emit('nodes',['graph','node','type'],[(gid,k,idof(drv.cuGraphNodeGetType,n,ct.c_int)) for n,k in ids.items()])
        count=ct.c_size_t();call(drv.cuGraphGetEdges_v2,h,None,None,None,ct.byref(count))
        src=(ptr*count.value)();dst=(ptr*count.value)()
        # CUgraphEdgeData is eight bytes. Nonzero ports may allow programmatic launch.
        info=((ct.c_ubyte*8)*count.value)()
        call(drv.cuGraphGetEdges_v2,h,src,dst,info,ct.byref(count))
        emit('edges',['graph','pred','succ','from_port','to_port','dependency_type'],[(gid,ids[x],ids[y],payload[0],payload[1],payload[2]) for x,y,payload in zip(src,dst,info)])
        g._stall_template_id=gid
    def inst(g):
        eid=idof(cupti.cuptiGetGraphExecId,g.raw_cuda_graph_exec(),ct.c_uint)
        g._stall_exec_id=eid;emit('execs',['graph','exec'],[(g._stall_template_id,eid)])
    orig=torch.cuda.CUDAGraph.capture_begin
    def begin(g,*args,**kwargs):
        g.register_capture_end_hook(capture);g.register_post_instantiate_hook(inst)
        return orig(g,*args,**kwargs)
    torch.cuda.CUDAGraph.capture_begin=begin
    replay=torch.cuda.CUDAGraph.replay
    def launch(g):
        torch.cuda.nvtx.range_push(f'p2_replay_{getattr(g,"_stall_template_id",-1)}_{getattr(g,"_stall_exec_id",-1)}')
        try:return replay(g)
        finally:torch.cuda.nvtx.range_pop()
    torch.cuda.CUDAGraph.replay=launch
