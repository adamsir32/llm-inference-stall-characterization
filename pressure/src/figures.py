"""Rebuild report figures from measurements. Error bars/point clouds use independent service restarts."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parents[1];tables=root/"tables";dest=root/"figures";dest.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":140,"savefig.dpi":235,"font.family":"DejaVu Sans"})
blue="#166b89";green="#287f62";orange="#bd602c";gray="#656c72";purple="#705098"
def get(n):return pd.read_csv(tables/n) if (tables/n).exists() else pd.DataFrame()
def finish(fig,name):
    fig.tight_layout();fig.savefig(dest/(name+".png"),bbox_inches="tight");plt.close(fig)
reservation=get("reservation_interactions.csv")
if len(reservation):
    observed=reservation[reservation.protocol & reservation.observer.eq(1)].sort_values("rep")
    if len(observed):
        panels=(("max_new_GiB","Peak waiting allocation"),("cross_session_pages_GiB","Verified cross-session reloads"),
                ("load_GiB","All host-to-device traffic"))
        arms=(("cascadebase","cascadecap"),("cascadeblock","cascadeblockcap"))
        fig,axes=plt.subplots(1,3,figsize=(9.5,3.55))
        for ax,(metric,title) in zip(axes,panels):
            for idx,(_,seed) in enumerate(observed.iterrows()):
                for j,(off,on) in enumerate(arms):
                    values=seed[[off+"_"+metric,on+"_"+metric]]
                    if values.isna().any():continue
                    ax.plot([3*j,3*j+1],values.astype(float),color=(blue,orange,purple)[idx%3],
                            marker=("o","s","^")[idx%3],markersize=4,
                            label=f"Seed {int(seed.rep)}" if j==0 else None)
            ax.set_title(title,fontsize=10);ax.set_ylabel("GiB")
            ax.set_xticks([0,1,3,4],["Off","On","Off","On"]);ax.set_xlim(-0.4,4.4);ax.set_ylim(bottom=0)
            for x,label in [(0.5,"Layer-major"),(3.5,"Block-major")]:
                ax.text(x,-.18,label,ha="center",va="top",transform=ax.get_xaxis_transform(),fontsize=8)
            ax.grid(axis="y",alpha=.18)
        handles,labels=axes[0].get_legend_handles_labels()
        if handles:fig.legend(handles,labels,loc="upper center",ncol=len(handles),frameon=False)
        fig.tight_layout(rect=(0,.08,1,.87));fig.savefig(dest/"reservation_cascade.png",bbox_inches="tight");plt.close(fig)
waits=get("software_pending_waits.csv")
parts=get("software_slices.csv.gz")
if not waits.empty and not parts.empty:
    modes=["pr70741default","pr70741mid"]
    paired=waits[waits.verified & waits["mode"].isin(modes) & waits.B.isin([8,16]) & waits.rep.isin([0,1,3])]
    if len(paired)==12 and not paired.duplicated(["B","rep","mode"]).any():
        fig,axes=plt.subplots(2,1,figsize=(8.3,4.8),sharex=True)
        for ax,b,title in zip(axes,[8,16],["8 decode peers  ·  2 GiB + 16 MiB","16 mixed peers  ·  4 GiB + 128 MiB"]):
            rows=paired[paired.B.eq(b)].set_index(["mode","rep"])
            labels=[]
            for y,(mode,rep) in enumerate((mode,rep) for mode in modes for rep in (3,0,1)):
                row=rows.loc[mode,rep]
                labels.append(f"{'Default' if mode==modes[0] else 'Mid'}   ·   seed {rep}")
                slices=parts[parts.run.eq(row.run) & parts.job.eq(row.long_job) & parts.other_pending.gt(0)]
                inside=slices.t.between(row.short_handoff_end,row.first_short_submit)
                offsets=(slices.loc[inside,"t"]-row.short_handoff_end)/1e6
                ax.hlines(y,0,row.short_host_wait_ms,color="#b9cdd4",lw=3,zorder=1)
                ax.scatter(offsets,np.full(len(offsets),y),marker="|",s=45,color=orange,linewidths=1)
                ax.plot(row.short_host_wait_ms,y,marker="D",color=blue,ms=3.7)
            ax.set_yticks(range(len(labels)),labels)
            ax.set_ylim(len(labels)-.45,-.55)
            ax.set_xlim(-2,max(paired.short_host_wait_ms)*1.05)
            ax.set_title(title,loc="left",fontsize=10)
            ax.grid(axis="x",alpha=.2)
        axes[-1].set_xlabel("Milliseconds after worker accepted the short restore")
        axes[0].legend(handles=[
            Line2D([],[],color=orange,marker="|",ls="none",ms=9,label="Long slice at queue head"),
            Line2D([],[],color=blue,marker="D",ls="none",ms=4,label="First short backend call")],
            loc="upper right",fontsize=8)
        finish(fig,"pending_queue_timeline")
presets=get("preset_pairs.csv")
if not presets.empty:
    matched=presets[presets.fixed_length_audited & presets.observer.eq(0) &
                    presets["mode"].eq("pr70741mid") & presets.reference.eq("pr70741default")]
    if len(matched):
        fig,ax=plt.subplots(figsize=(6.9,3.7))
        ax.axhline(0,color=gray,linewidth=.8);ax.axvline(0,color=gray,linewidth=.8)
        for b,group in matched.groupby("B"):
            symbol,color=("o",blue) if b==8 else ("s",orange)
            ax.scatter(group.delta_wave_ms,group.delta_short_ms,marker=symbol,s=54,
                       facecolors=[color if exact else "white" for exact in group.same_outputs],edgecolors=color,linewidths=1.6)
        key=[Line2D([],[],color=color,ls="",marker=shape,label=name)
             for color,shape,name in ((blue,"o","8 decode peers"),(orange,"s","16 mixed peers"))]
        key.append(Line2D([],[],color=gray,ls="",marker="o",mfc="white",label="At least one output differed"))
        ax.set(xlabel="Change in foreground wave duration (ms)",ylabel="Change in short restore time to first token (ms)")
        ax.grid(alpha=.14);ax.legend(handles=key,fontsize=8,loc="upper left",bbox_to_anchor=(1,1))
        finish(fig,"paired_preset_tradeoff")
w=get("waves.csv")
if not w.empty:
    x=w[(w.gpu==48)&(w["mode"]=="native")&(w.cpu==24)&(w.N>=0)]
    groups=sorted(set(zip(x.B,x.N)),key=lambda p:(p[1]==65536,p[0],p[1]))
    fig,(ax,by)=plt.subplots(1,2,figsize=(9,3.5))
    for i,(b,n) in enumerate(groups):
        z=x[(x.B==b)&(x.N==n)]
        for dx,col,color in [(-.14,"store_GiB",blue),(.14,"load_GiB",orange)]:
            vals=z[col].dropna()
            if len(vals):
                ax.scatter(np.full(len(vals),i+dx)+np.linspace(-.04,.04,len(vals)),vals,c=color,s=20,alpha=.8)
                ax.plot([i+dx-.09,i+dx+.09],[vals.median()]*2,color=color,lw=2.2)
        a=z[z.observer==1]
        for dx,col,color in [(-.12,"max_remote_GiB",purple),(.12,"max_new_GiB",green)]:
            vals=a[col].dropna()
            if len(vals):by.scatter(np.full(len(vals),i+dx),vals,c=color,s=22)
    for a in (ax,by):
        a.set_xticks(range(len(groups)),[f"{b}×{n//1024}K" if n else f"{b}×native" for b,n in groups],rotation=28,ha="right");a.grid(axis="y",alpha=.18)
    ax.set_yscale("symlog",linthresh=.05);ax.set_ylabel("Transferred per wave (GiB)");by.set_ylabel("Peak KV held during remote wait (GiB)")
    ax.legend([Line2D([],[],marker="o",color=blue,ls=""),Line2D([],[],marker="o",color=orange,ls="")],["CPU writeback","GPU restore"],fontsize=8)
    by.legend([Line2D([],[],marker="o",color=purple,ls=""),Line2D([],[],marker="o",color=green,ls="")],["All referenced blocks","New allocator checkouts"],fontsize=8)
    finish(fig,"traffic")
timelines=get("timeline.csv.gz")
tl=timelines[(timelines.B==32)&(timelines.N==32768)] if len(timelines) else timelines
if not tl.empty:
    tl=tl[tl.run==tl.run.iloc[0]];sessions=sorted(tl.session.unique(),key=lambda s:int(s.split("-")[-1]))
    fig,ax=plt.subplots(figsize=(10,6.4))
    for i,s in enumerate(sessions):
        for k,c in [("model",blue),("tool",orange),("restore",purple)]:
            rr=tl[(tl.session==s)&(tl.kind==k)]
            if len(rr):ax.broken_barh([(r.start/1e9,(r.end-r.start)/1e9) for r in rr.itertuples()],(i-.38,.75),facecolors=c)
    ax.set_yticks(range(len(sessions)),sessions,fontsize=6);ax.set_xlabel("Seconds after first session started")
    ax.set_ylim(-1,len(sessions));ax.grid(axis="x",alpha=.18)
    ax.legend([Line2D([],[],color=c,lw=4) for c in (blue,orange,purple)],["Model call","Tool","Owned load to admission"],fontsize=8,loc="lower right")
    finish(fig,"timeline")
if len(timelines):
    from collections import Counter
    from trace_analysis import union
    selected=timelines[timelines.B>=64]
    groups=list(selected.groupby(["B","N","run"],sort=True))
    if groups:
        fig,axes=plt.subplots(len(groups),1,figsize=(9,2.3*len(groups)),squeeze=False)
        legend=[]
        for line,((b,n,run),events) in enumerate(groups):
            ax=axes[line,0]
            for kind,color in (("session",gray),("model",blue),("tool",orange),("restore",purple)):
                changes=Counter()
                for _,one in events[events.kind==kind].groupby("session"):
                    for start,end in union(zip(one.start,one.end)):
                        changes[start]+=1;changes[end]-=1
                stamps=sorted(changes)
                artist,=ax.step(np.asarray(stamps)/1e9,np.cumsum([changes[s] for s in stamps]),where="post",lw=1,color=color)
                if line==0:legend.append(artist)
            ax.set_title(f"{b} agents · "+(f"{n//1024}K augmented reference" if n>0 else "unextended source workflow"),loc="left",fontsize=9)
            ax.set(ylabel="Sessions",ylim=(-2,b+3));ax.grid(alpha=.18)
        axes[-1,0].set_xlabel("Seconds after first session started")
        axes[0,0].legend(legend,["Unfinished","Model call in progress","Tool executing","Owned load to admission"],loc="upper right",fontsize=7,ncols=2)
        finish(fig,"concurrency")
pool=get("pools.csv.gz")
if not pool.empty:
    target=pool[(pool.B==64)&(pool.N==16384)&(pool["mode"]=="native")&(pool.gpu==48)]
    if not target.empty:
        g=target[target.run==target.run.iloc[0]].sort_values("seconds")
        fig,ax=plt.subplots(figsize=(8.3,3.0))
        for col,c,n in [("gpu_referenced_GiB",blue,"GPU referenced"),("cpu_occupied_GiB",orange,"CPU occupied"),("cpu_evictable_GiB",green,"CPU evictable")]:
            if col in g:ax.step(g.seconds,g[col],where="post",lw=1.0,c=c,label=n)
        ax.set(xlabel="Seconds after first session started",ylabel="GiB");ax.grid(axis="y",alpha=.2);ax.legend(ncols=3,fontsize=8);finish(fig,"workingset")
p=get("pareto.csv")
if not p.empty:
    fig,ax=plt.subplots(figsize=(6.4,3.8))
    for mode,mark in [(0,"o"),(1,"s"),(2,"^")]:
        ss=p[p["mode"]==mode];sc=ax.scatter(ss.bw,ss.short_p95_us,c=np.log10(ss.cpu_us.clip(lower=1)),marker=mark,cmap="viridis",vmin=np.log10(p.cpu_us.clip(lower=1)).min(),vmax=np.log10(p.cpu_us).max(),s=63,edgecolor=np.where(ss.front,"black","none"),label=["Individual","Batch API","Graph"][mode])
    ax.set_xlabel("Long transfer throughput (GB/s)");ax.set_ylabel("Short completion p95 (µs)");ax.set_yscale("log");ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.colorbar(sc,ax=ax,label="log10 producer CPU time (µs)");finish(fig,"pareto")
ar=get("arb.csv.gz")
if not ar.empty:
    a=ar[(ar.series=="arbitration")&(ar.frag==524288)&(ar.split==1)&(ar.dir==0)&(ar["phase"]==65)&ar.arrived_during]
    fig,ax=plt.subplots(figsize=(5.8,3.3))
    for (sz,rr),color in zip(a.groupby("short_bytes"),[blue,green,orange,purple]):
        r=rr.groupby("long_bytes").short_amp.median();ax.plot(r.index/2**30,r.values,"o-",color=color,label=f"{sz//2**20} MiB")
    ax.axhline(1,color=gray,lw=.8,ls="--");ax.set(xlabel="Long transfer (GiB)",ylabel="Median short latency / isolated");ax.legend(title="Short request",fontsize=7);ax.grid(alpha=.18);finish(fig,"fairness")
fg=get("foreground.csv.gz")
if not fg.empty:
    f=fg[(fg["mode"]=="native")&(fg.B==16)&(fg.tools==0)&(fg.observer==0)&(fg.exact==True)]
    fig,ax=plt.subplots(figsize=(6.3,3.4))
    for i,((d,g,k),gdf) in enumerate(f.groupby(["direction","frag","depth"])):
        z=gdf.groupby("rep").ditl95.median()
        ax.scatter([i]*len(z),z,c=blue,s=22);ax.plot([i-.18,i+.18],[z.median()]*2,c=orange,lw=2)
        ax.text(i,-.09,f"{d}\n{g}M / {k}",transform=ax.get_xaxis_transform(),ha="center",va="top",fontsize=8)
    ax.axhline(0,color=gray,lw=.8);ax.set_xticks([]);ax.set_ylabel("Paired change in request p95 ITL (ms)");ax.grid(axis="y",alpha=.2);finish(fig,"foreground")
l=get("layers.csv")
if not l.empty:
    f=l[l["sample"]>0];fig,ax=plt.subplots(figsize=(6.7,3.5))
    for label,rr in f.groupby(["layout","group"]):
        g=rr.groupby("length");ax.plot([x//1024 for x in sorted(rr.length.unique())],g.end_ms.median(),"o-",label=f"{label[0]} / {label[1]}")
    ax.set(xlabel="Prefix length (Ki tokens)",ylabel="Full single-token forward (ms)");ax.legend(fontsize=7,ncols=2);ax.grid(alpha=.2);finish(fig,"layers")
native_cpu=get("native_restore_cpu.csv")
captures=get("natural_cupti_jobs.csv.gz")
if len(native_cpu) and len(captures):
    long=captures[captures.size_class.eq("long") & captures.activities.eq(1) & captures.api_correlations.eq(1)]
    if len(long):
        single=long[long.rep==long.rep.min()].sort_values("api_start").head(10)
        fig,(cpu,device)=plt.subplots(1,2,figsize=(9,3.75),gridspec_kw={"width_ratios":[.94,1.5]})
        for label,color,name in (("short",blue,"≤16 MiB"),("long",orange,"≥1 GiB")):
            subset=native_cpu[native_cpu.size_class.eq(label)].sort_values("rep")
            cpu.plot(subset.rep,subset.submit_cpu_p50_us/1000,marker="o",color=color,label=name)
        cpu.set(yscale="log",xticks=sorted(native_cpu.rep.unique()),xlabel="Native process repeat",
                ylabel="Median CPU time in backend (ms)",title="A   Engine timing without CUPTI")
        cpu.grid(axis="y",alpha=.2);cpu.legend(fontsize=8)
        y=np.arange(len(single))
        device.barh(y-.15,(single.api_end-single.api_start)/1e6,height=.27,color=blue,label="CUDA API")
        device.barh(y+.15,(single.last_copy-single.first_copy)/1e6,left=(single.first_copy-single.api_start)/1e6,
                    height=.27,color=orange,label="Reported H2D activity")
        device.set(yticks=y,yticklabels=[str(v) for v in single.job],xlabel="Time from CUDA API entry (ms)",
                   ylabel="Long restore job ID",title="B   Byte-matched job timeline")
        device.invert_yaxis();device.grid(axis="x",alpha=.18);device.legend(fontsize=8,loc="upper right")
        finish(fig,"long_restore_api")
