"""Only compare host work and DMA when their measured execution envelopes actually intersect."""
import pandas as pd
from trace_analysis import tables,save,union,clip,measure

def read(name):
    path=tables/name
    return pd.read_csv(path,low_memory=False) if path.exists() else pd.DataFrame()

def run():
    tools=read("host_tools.csv.gz");arb=read("arb.csv.gz")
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
