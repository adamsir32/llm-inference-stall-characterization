"""Aggregate independent CUDA process repeats, leaving missing pairs and failed runs explicit."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean,median,stdev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np

p=argparse.ArgumentParser();p.add_argument("--raw",type=Path,default=Path("raw"));args=p.parse_args()
root=Path(__file__).resolve().parents[1]
fig=root/"figures";tables=root/"tables";fig.mkdir(exist_ok=True);tables.mkdir(exist_ok=True)
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def write(name,rows):
    if not rows:return
    with (tables/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def bounds(values):
    # A process, not a descriptor or trial, is an independent unit.
    if len(values)!=3:return (None,None)
    half=4.30265273*stdev(values)/(3**.5)
    return mean(values)-half,mean(values)+half
def summarize(group):
    result=[]
    for k,units in group.items():
        vals=[median(v) for v in units.values()]
        lo,hi=bounds(vals)
        result.append(dict(zip(group.keyspec,k),processes=len(vals),median=median(vals),mean=mean(vals),ci95lo=lo,ci95hi=hi))
    return result
class ByRun(defaultdict):
    def __init__(self,keys):
        super().__init__(lambda:defaultdict(list));self.keyspec=keys
dma=ByRun(["kib","direction","layout","mode","metric"])
for path in args.raw.glob("dma-r*/*/stdout.csv"):
    if not (path.parent/"done.json").exists():continue
    for r in read(path):
        if int(r["verified"])!=1 or int(r["trial"])<0:continue
        nbytes=int(r["bytes"]);entries=int(r["entries"]);us=float(r["wall_us"])
        fields={k:int(r[k]) for k in ("kib","direction","layout","mode")}
        rep=int(r["rep"])
        for m,v in dict(GBs=nbytes/us/1000,submit_us=float(r["submit_us"]),prepare_us=float(r["prep_us"]),
                prepare_thread_us=float(r["prep_thread_us"]),api_thread_us=float(r["submit_thread_us"]),
                entries_per_s=entries/float(r["submit_us"])*1e6,
                device_ms=max(float(r["event0_ms"]),float(r["event1_ms"]))).items():
            dma[(*fields.values(),m)][rep].append(v)
stats=summarize(dma);write("dma_granularity.csv",stats)
queued=ByRun(["kib","depth","metric"])
for path in args.raw.glob("prequeue-r*/*/stdout.csv"):
    if not (path.parent/"done.json").exists():continue
    for r in read(path):
        if int(r["gate_timeout"]) or not int(r["verified"]):continue
        k=int(r["kib"]);n=int(r["submitted"]);rep=int(r["rep"]);depth=int(r["depth_cap"])
        rate=n*1e6/float(r["submit_us"])
        for metric,value in dict(commands_per_s=rate,rate_times_bytes_GBs=rate*k*1024/1e9,
                                 prequeued_GBs=n*k*1024/(float(r["device_ms"])*1e6)).items():
            queued[k,depth,metric][rep].append(value)
qrows=summarize(queued);write("producer_device.csv",qrows)
if qrows:
    plot,ax=plt.subplots(figsize=(8,4))
    for metric,label in (("rate_times_bytes_GBs","Submission rate × bytes per entry"),("prequeued_GBs","Prequeued H2D execution")):
        rr=sorted((r for r in qrows if r["depth"]==256 and r["metric"]==metric),key=lambda r:r["kib"])
        ax.plot([r["kib"] for r in rr],[r["median"] for r in rr],marker=".",label=label)
    rr=sorted((r for r in stats if (r["direction"],r["layout"],r["mode"],r["metric"])==(0,1,0,"GBs")),key=lambda r:r["kib"])
    ax.plot([r["kib"] for r in rr],[r["median"] for r in rr],marker=".",label="Online end-to-end")
    ax.set_xscale("log",base=2);ax.set_yscale("log");ax.legend();ax.grid(alpha=.2)
    ax.set(xlabel="Fragment (KiB)",ylabel="GB/s (log scale)",title="Independent host production and device execution probes")
    plot.tight_layout();plot.savefig(fig/"producer_device.png",dpi=175);plt.close(plot)
if stats:
    fig1,axes=plt.subplots(1,3,figsize=(13,3.8),sharey=True)
    for direction,ax in enumerate(axes):
        for mode,label in enumerate(["individual","batch API","graph","SM 8 CTA","SM 114 CTA"]):
            vals=sorted((r for r in stats if (r["direction"],r["layout"],r["mode"],r["metric"])==(direction,1,mode,"GBs")),key=lambda r:r["kib"])
            if vals:ax.plot([r["kib"] for r in vals],[r["median"] for r in vals],marker=".",label=label)
        ax.set_xscale("log",base=2);ax.grid(alpha=.2);ax.set_title(["H2D","D2H","Bidirectional aggregate"][direction]);ax.set_xlabel("Fragment (KiB)")
    axes[0].set_ylabel("End-to-end GB/s");axes[-1].legend(fontsize=8)
    fig1.tight_layout();fig1.savefig(fig/"dma.png",dpi=170);plt.close(fig1)
ops=ByRun(["op","mode","metric"])
for path in args.raw.glob("operators-r*/*/operators.csv"):
    if not (path.parent/"done.json").exists():continue
    rows=read(path);ref=defaultdict(list)
    for r in rows:
        if int(r["correct"])!=1:raise ValueError(path)
        ref[r["op"],r["mode"]].append(r)
    for (op,mode),values in ref.items():
        if mode=="alone" or mode.endswith("_copy_only"):continue
        opref=median(float(r["op_ms"]) for r in ref[op,"alone"])
        cpref=median(float(r["copy_ms"]) for r in ref[op,mode+"_copy_only"])
        for r in values:
            oms=float(r["op_ms"]);cms=float(r["copy_ms"]);rep=int(r["rep"])
            for m,v in dict(op_slowdown_pct=100*(oms/opref-1),copy_slowdown_pct=100*(cms/cpref-1),
                       overlap_pct=100*float(r["overlap_ms"])/oms,delta_op_us=1000*(oms-opref)/int(r["graph_ops"])).items():
                ops[op,mode,m][rep].append(v)
osum=summarize(ops);write("operator_interference.csv",osum)
if osum:
    ro=sorted({r["op"] for r in osum});co=sorted({r["mode"] for r in osum})
    values={(r["op"],r["mode"]):r["median"] for r in osum if r["metric"]=="op_slowdown_pct"}
    m=np.array([[values.get((o,c),np.nan) for c in co] for o in ro])
    f,ax=plt.subplots(figsize=(9,4.8));limit=max(5,np.nanmax(abs(m)))
    im=ax.imshow(m,cmap="RdBu_r",norm=SymLogNorm(linthresh=5,vmin=-limit,vmax=limit),aspect="auto")
    ax.set(xticks=range(len(co)),xticklabels=co,yticks=range(len(ro)),yticklabels=ro,title="Matched standalone operator slowdown (%)")
    for i in range(len(ro)):
        for j in range(len(co)):ax.text(j,i,f"{m[i,j]:.1f}",ha="center",va="center",fontsize=8)
    f.colorbar(im,ax=ax,label="% (symmetric log scale)");f.tight_layout();f.savefig(fig/"operators.png",dpi=170);plt.close(f)
print(len(stats),"DMA rows;",len(osum),"operator rows")
