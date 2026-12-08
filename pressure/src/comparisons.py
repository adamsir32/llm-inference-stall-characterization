"""Require same inputs and all sequence digests for counterfactuals; keep divergent comparisons in denominators."""
import numpy as np
import pandas as pd
from pathlib import Path
from trace_analysis import tables,save
def get(name):
    p=tables/name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()
def interval(values):
    x=np.asarray([i for i in values if pd.notna(i)],dtype=float)
    if len(x)<2:return [None,None]
    from scipy.stats import t
    w=float(t.ppf(.975,len(x)-1))*x.std(ddof=1)/np.sqrt(len(x))
    return [x.mean()-w,x.mean()+w]
def paired():
    joins=get("joins.csv.gz");rows=[];process_stats=[]
    if len(joins):
        keys=["rep","gpu","cpu","observer","B","L","S","background"]
        for _,block in joins.groupby(keys):
            for m,g in block.groupby("mode"):
                arms={a:d for a,d in g.groupby("arm")}
                if "restore" not in arms:continue
                for label,arm in [("restore_vs_resident","resident"),("restore_vs_split","split"),("restore_vs_peer_only","peer_only"),("mode_vs_native",None)]:
                    a=arms["restore"]
                    b=block[(block["mode"]=="native")&(block.arm=="restore")] if arm is None else arms.get(arm,pd.DataFrame())
                    if b.empty or label=="mode_vs_native" and m=="native":continue
                    pairs=a.merge(b,on=["role","id"],suffixes=("","_b"))
                    exact=(pairs.sha==pairs.sha_b).all()
                    expected=(a.L.iloc[0]+a.S.iloc[0])*131072
                    def bytesok(d,needed):
                        v=d.h2d.iloc[0]
                        return pd.notna(v) and v==needed
                    match=bytesok(a,expected) and (bytesok(b,expected) if arm in (None,"split") else (pd.isna(b.h2d.iloc[0]) or bytesok(b,0)))
                    ds=pairs[pairs.role=="donors"];peers=pairs[pairs.role=="peers"]
                    donor=float((ds.end-ds.returned).min()-(ds.end_b-ds.returned_b).min())/1e6 if len(ds) else None
                    last=(float((peers.end-peers.start.min()).max())-float((peers.end_b-peers.start_b.min()).max()))/1e6 if len(peers) else None
                    item={k:a.iloc[0][k] for k in keys}
                    rows.append(dict(**item,mode=m,label=label,n=len(pairs),exact=bool(exact),byte_match=bool(match),
                            expected=expected,actual=a.h2d.iloc[0],donor_long_ttft_delta_ms=ds[ds.id==0].ttft.sub(ds[ds.id==0].ttft_b).mean(),
                            donor_short_ttft_delta_ms=ds[ds.id==1].ttft.sub(ds[ds.id==1].ttft_b).mean(),
                            earliest_donor_after_tool_delta_ms=donor,peer_last_delta_ms=last,peer_p95_itl_delta_ms=(peers.itl95-peers.itl95_b).median(),
                            slower_peers=int((peers.tct>peers.tct_b).sum()),peers=len(peers)))
    save("join_pairs.csv",rows)
    req=get("requests.csv.gz");sessions=get("sessions.csv.gz");waves=get("waves.csv")
    wr=[]
    if len(waves):
        for (rep,b,n,g,w,obs),block in waves.groupby(["rep","B","N","gap","wait","observer"]):
            for _,x in block.iterrows():
                peers=block[(block["mode"]=="native")&(block.gpu==x.gpu)]
                if peers.empty:continue
                if x.gpu==48:peers=peers[peers.cpu==24]
                else:peers=peers[peers.cpu==4]
                if peers.empty:continue
                y=peers.iloc[0]
                if y.run==x.run:continue
                def data(z):
                    return req[(req.run==z.run)&(req.B==b)&(req.N==n)&(req.gap==g)&(req.wait==w)].sort_values(["session","arr"])
                a,c=data(x),data(y)
                ids=[v for v in sorted(set(a.session)&set(c.session)) if list(zip(a[a.session==v].input_sha,a[a.session==v].output_sha))==list(zip(c[c.session==v].input_sha,c[c.session==v].output_sha))]
                sx=sessions[(sessions.run==x.run)&(sessions.B==b)&(sessions.N==n)].set_index("session")
                sy=sessions[(sessions.run==y.run)&(sessions.B==b)&(sessions.N==n)].set_index("session")
                good=sorted(set(ids)&set(sx.index)&set(sy.index));diff=(sx.loc[good,"TCT_ms"]-sy.loc[good,"TCT_ms"]) if good else pd.Series(dtype=float)
                wr.append(dict(rep=rep,B=b,N=n,gap=g,wait=w,observer=obs,mode=x["mode"],gpu=x.gpu,cpu=x.cpu,ref_cpu=y.cpu,total=x.sessions,exact_sessions=len(good),matched_tct_delta_ms=diff.median(),matched_slower=int((diff>0).sum()),
                           wave_delta_s=x.wall_s-y.wall_s,goodput_delta=x.goodput180-y.goodput180,load_delta_GiB=x.load_GiB-y.load_GiB,store_delta_GiB=x.store_GiB-y.store_GiB))
    save("agent_pairs.csv",wr)
    if len(waves):
        for key,block in waves.groupby(["mode","gpu","cpu","B","N","gap","wait","observer"]):
            row=dict(zip(["mode","gpu","cpu","B","N","gap","wait","observer"],key))
            row.update(independent=block.rep.nunique(),sessions=block.sessions.sum(),calls=block.calls.sum())
            for col in ("wall_s","tct_p95_ms","ttft_p95_ms","load_GiB","store_GiB","output_tok_s","goodput180","max_new_GiB"):
                reps=block.groupby("rep")[col].mean();lo,hi=interval(reps.dropna());row[col]=reps.median();row[col+"_low"]=lo;row[col+"_high"]=hi
            process_stats.append(row)
    save("process_intervals.csv",process_stats)
    print("controlled and agent comparisons",len(rows),len(wr))
if __name__=="__main__":paired()
