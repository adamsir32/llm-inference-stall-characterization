"""Only compare host work and DMA when their measured execution envelopes actually intersect."""
import pandas as pd
from comparisons import interval
from trace_analysis import tables,save,union,clip,measure

def read(name):
    path=tables/name
    return pd.read_csv(path,low_memory=False) if path.exists() else pd.DataFrame()

def issuer_comparison(arb):
    if arb.empty:return
    data=arb[(arb.series=="arbitration") & arb.long_bytes.eq(2**30) & arb.short_bytes.eq(16*2**20) &
             arb["mode"].eq(1) & arb.group.eq(32) & arb.depth.eq(4) & arb.phase.eq(35)].copy()
    if data.empty:return
    # The C++ producer truncates this scheduled offset to integer microseconds.
    release=(data.long_bytes/50000*data.phase/100).astype(int)
    data["dispatch_us"]=data.short_call_us-release
    data["submit_us"]=data.short_ret_us-data.short_call_us
    data["finish_hi_us"]=1000*data.short_end_ms-release
    data["finish_lo_us"]=data.finish_hi_us-data.anchor_uncert_us
    data["finish_mid_us"]=(data.finish_hi_us+data.finish_lo_us)/2
    data["after_call_us"]=data.finish_mid_us-data.dispatch_us
    data["release_in_long"]=(release>=1000*data.long_begin_ms) & (release<=1000*data.long_end_ms-data.anchor_uncert_us)
    metrics=["dispatch_us","submit_us","after_call_us","finish_mid_us","finish_lo_us","finish_hi_us","bw"]
    pairs=[]
    for (run,rep,frag,direction),rows in data.groupby(["run","rep","frag","dir"]):
        inline=rows[rows.split.eq(0)];separate=rows[rows.split.eq(1)]
        if inline.empty or separate.empty:continue
        if sorted(inline['sample'])!=sorted(separate['sample']):raise ValueError("issuer repeat mismatch")
        a=inline[metrics].median();b=separate[metrics].median()
        pairs.append(dict(run=run,rep=rep,frag=frag,dir=direction,depth_bytes=4*32*frag,
                          samples_per_arm=len(inline),definitely_in_long=int(rows.release_in_long.sum()),
                          inline_dispatch_us=a.dispatch_us,thread_dispatch_us=b.dispatch_us,
                          dispatch_delta_us=b.dispatch_us-a.dispatch_us,submit_delta_us=b.submit_us-a.submit_us,
                          after_call_delta_us=b.after_call_us-a.after_call_us,finish_delta_us=b.finish_mid_us-a.finish_mid_us,
                          clock_delta_lo_us=b.finish_lo_us-a.finish_hi_us,clock_delta_hi_us=b.finish_hi_us-a.finish_lo_us,
                          long_bw_delta_GBs=b.bw-a.bw))
    save("issuer_pairs.csv",pairs)
    if not pairs:return
    summary=[]
    for (frag,direction),g in pd.DataFrame(pairs).groupby(["frag","dir"]):
        low,high=interval(g.finish_delta_us)
        summary.append(dict(frag=frag,dir=direction,depth_MiB=4*32*frag/2**20,processes=g.run.nunique(),
                            samples=int(2*g.samples_per_arm.sum()),definitely_in_long=int(g.definitely_in_long.sum()),
                            dispatch_delta_us=g.dispatch_delta_us.mean(),after_call_delta_us=g.after_call_delta_us.mean(),
                            finish_delta_us=g.finish_delta_us.mean(),finish_ci_low_us=low,finish_ci_high_us=high,
                            clock_low_us=g.clock_delta_lo_us.mean(),clock_high_us=g.clock_delta_hi_us.mean(),
                            long_bw_delta_GBs=g.long_bw_delta_GBs.mean()))
    save("issuer_intervals.csv",summary)

def run():
    tools=read("host_tools.csv.gz");arb=read("arb.csv.gz")
    issuer_comparison(arb)
    if tools.empty:return
    engines=tools.series.isin(["native","priority"])
    tools["condition"]=tools.series
    tools.loc[engines & tools.direction.eq("none"),"condition"]="inference"
    tools.loc[engines & ~tools.direction.eq("none"),"condition"]="inference+"+tools.direction.fillna("")
    active=tools.series.eq("host-alone") | (tools.series.eq("host-dma") & (tools.dma_event_envelope_ms>=.5*tools.wall_ms)) | (engines&(tools.foreground_envelope_ms>=.5*tools.wall_ms))
    chosen=tools[active].copy()
    chosen["offcpu_upper_ms"]=(chosen.wall_ms-chosen.cpu_ms).clip(lower=0)
    chosen["effective_GBs"]=chosen.bytes/chosen.wall_ms/1e6
    strata=chosen.groupby(["series","condition","rep","tool"],as_index=False).agg(ops=("tool","size"),wall_ms=("wall_ms","median"),wall_p95=("wall_ms",lambda v:v.quantile(.95)),cpu_ms=("cpu_ms","median"),offcpu_upper_ms=("offcpu_upper_ms","median"),effective_GBs=("effective_GBs","median"))
    save("host_process.csv",strata.to_dict("records"))
    if arb.empty:return
    controls=arb[arb.series.eq("host-control")]
    rows=[]
    for name,g in arb[arb.series.eq("host-dma")].groupby("run"):
        samples=tools[tools.run==name]
        windows=union(zip(samples.start,samples.end))
        for _,a in g.iterrows():
            t=a.anchor_ns;span=(int(t+1e6*a.long_begin_ms),int(t+1e6*a.long_end_ms))
            overlap=measure(clip([span],windows))/max(1,span[1]-span[0])
            ref=controls[(controls.rep==a.rep)&(controls.case_id==a.case_id)&(controls["sample"]==a["sample"])]
            if len(ref)!=1:continue
            b=ref.iloc[0]
            if any(a[k]!=b[k] for k in ("dir","frag","depth","split","mode","short_bytes","long_bytes")):raise ValueError("host DMA control mismatch")
            rows.append(dict(run=name,rep=a.rep,dir=a.dir,split=a.split,sample=a["sample"],overlap=overlap,
                       bw_delta_pct=100*(a.bw/b.bw-1),api_wall_delta_us=a.api_wall_us-b.api_wall_us,
                       api_cpu_delta_us=a.api_cpu_us-b.api_cpu_us,short_latency_delta_us=a.short_latency_us-b.short_latency_us))
    save("host_dma_pairs.csv",rows)

if __name__=="__main__":run()
