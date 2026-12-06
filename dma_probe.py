"""H2D head-of-line and completion-observation controls on a CUDA copy engine."""
import csv,random,sys,time
from pathlib import Path
import torch
b=int(sys.argv[1]);out=Path('results')/f'dma_{b}';out.mkdir(exist_ok=False)
sizes=[0,128,512];g=torch.cuda
src=torch.empty(512*2**20,dtype=torch.uint8,pin_memory=True).fill_(71);dev=torch.empty_like(src,device='cuda')
crit_src=torch.arange(512,dtype=torch.int32,pin_memory=True);dst=torch.empty_like(crit_src,device='cuda')
s0=g.Stream();s1=g.Stream(priority=-1)
def trial(m,order):
    stamp=lambda:g.Event(enable_timing=True)
    origin,bs,be,cs,ce=[stamp() for _ in range(5)];origin.record();s0.wait_event(origin);s1.wait_event(origin)
    def bulk():
        with g.stream(s0):
            bs.record()
            if m:dev[:m*2**20].copy_(src[:m*2**20],non_blocking=True)
            be.record()
    def critical():
        with g.stream(s1):
            cs.record();dst.copy_(crit_src,non_blocking=True);ce.record()
    t=time.perf_counter_ns()
    if order=='bulk_first':bulk();critical()
    elif order=='critical_first':critical();bulk()
    else:
        with g.stream(s0):
            bs.record();dev[:16*2**20].copy_(src[:16*2**20],non_blocking=True)
        critical()
        with g.stream(s0):
            dev[16*2**20:m*2**20].copy_(src[16*2**20:m*2**20],non_blocking=True);be.record()
    submit=time.perf_counter_ns();ce.synchronize();obs=time.perf_counter_ns();be.synchronize()
    assert torch.equal(dst.cpu(),crit_src) and (not m or dev[m*2**20-1].item()==71)
    return [origin.elapsed_time(x) for x in (bs,be,cs,ce)]+[(submit-t)/1e6,(obs-t)/1e6]
trial(128,'bulk_first')
with (out/'dma.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow('block rep mib order bulk_start_ms bulk_end_ms critical_marker_ms critical_end_ms host_submit_ms host_observe_ms'.split())
    for rep in range(7):
        cases=[(m,order) for m in sizes for order in ('bulk_first','critical_first','interleave16') if m or order=='bulk_first']
        random.Random(442+b*19+rep).shuffle(cases)
        for m,order in cases:w.writerow([b,rep,m,order,*trial(m,order)])
