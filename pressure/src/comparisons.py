"""Require same inputs and all sequence digests for counterfactuals; keep divergent comparisons in denominators."""
import numpy as np
import pandas as pd
from pathlib import Path
from trace_analysis import tables,save,DENSE_LAYER_PARAMS
def get(name):
    p=tables/name
    return pd.read_csv(p,low_memory=False) if p.exists() else pd.DataFrame()

def verified_sequences(requests):
    signatures={}
    for session,rows in requests.sort_values("arr").groupby("session"):
        if rows.final_usage.eq(1).all() and rows[["input_sha","output_sha"]].notna().all().all():
            signatures[session]=tuple(zip(rows.input_sha,rows.output_sha))
    return signatures

def match_outputs(a,b):
    """Pair every expected foreground slot, and all donors if both arms have donors."""
    shared_roles=set(a.role)&set(b.role)
    aa=a[a.role.isin(shared_roles)]
    bb=b[b.role.isin(shared_roles)]
    pairs=aa.merge(bb,on=["role","id"],suffixes=("","_b"),validate="one_to_one")
    expected=int(a.B.iloc[0])
    if "donors" in shared_roles:
        expected+=4 if expected==12 else 2
    exact=(len(pairs)==len(aa)==len(bb)==expected and pairs.sha.notna().all()
           and (pairs.sha==pairs.sha_b).all())
    return pairs,exact
def interval(values):
    x=np.asarray([i for i in values if pd.notna(i)],dtype=float)
    if len(x)<2:return [None,None]
    # Two-sided Student 95% critical values. For df > 30 the final value is conservative.
    critical=(12.70620,4.30265,3.18245,2.77645,2.57058,2.44692,2.36462,2.30601,
              2.26216,2.22814,2.20099,2.17882,2.16037,2.14479,2.13145,2.11991,
              2.10982,2.10092,2.09302,2.08596,2.07961,2.07387,2.06866,2.06390,
              2.05954,2.05553,2.05184,2.04841,2.04523,2.04228)
    w=critical[min(len(x)-2,len(critical)-1)]*x.std(ddof=1)/np.sqrt(len(x))
    return [x.mean()-w,x.mean()+w]

def compare_policies(rows):
    """Require identical seeds, foreground roles, donor tokens and loaded bytes for a frontier."""
    keys=["gpu","cpu","B","L","S","background"]
    metrics=["donor_long_ttft_delta_ms","donor_short_ttft_delta_ms","peer_last_delta_ms","peer_p95_itl_delta_ms"]
    df=pd.DataFrame(rows)
    evidence=[]
    if df.empty:return evidence
    df=df[(df.label=="mode_vs_native")&(df.observer==0)&df.exact&df.byte_match]
    for settings,group in df.groupby(keys):
        base=dict(zip(keys,settings))
        candidates=[]
        for mode,g in group.groupby("mode"):
            repeats=g.groupby("rep")[metrics].median().dropna()
            row=dict(**base,mode=mode,reps=",".join(map(str,repeats.index)),n=len(repeats),
                     complete=set(repeats.index)=={0,1,2})
            for metric in metrics:
                row[metric]=repeats[metric].median()
                row[metric+"_mean_lo"],row[metric+"_mean_hi"]=interval(repeats[metric])
            candidates.append(row)
        if any(row["complete"] for row in candidates):
            candidates.append(dict(**base,mode="native",reps="0,1,2",n=3,complete=True,**dict.fromkeys(metrics,0.0)))
        for row in candidates:
            if row["complete"]:
                peers=[q for q in candidates if q["complete"] and all(q[k]<=row[k] for k in metrics) and any(q[k]<row[k] for k in metrics)]
                row["front"]=not peers;row["dominated_by"]=",".join(q["mode"] for q in peers)
            evidence.append(row)
    return evidence
def valid_counterfactual(arm):
    row=arm.iloc[0]
    wanted=row.expected if row.arm in ("pure_dma","resident_dma") else 0
    return (row.injected==row.injected_verified==row.injected_before_peer_end==wanted and
            row.h2d==(row.expected if row.arm=="restore" else 0))

def join_dma_interaction(group):
    names=("peer_only","pure_dma","resident","resident_dma")
    arms={name:group[group.arm.eq(name)] for name in names}
    if any(a.empty for a in arms.values()):return None
    first=arms["peer_only"].iloc[0]
    peers={name:arm[arm.role.eq("peers")].set_index("id",verify_integrity=True).sort_index() for name,arm in arms.items()}
    expected=set(range(first.B))
    peer_outputs=all(set(p.index)==expected and p.sha.notna().all() and p.sha.equals(peers["peer_only"].sha) for p in peers.values())
    _,donor_peer_outputs=match_outputs(arms["resident"],arms["resident_dma"])
    valid_bytes=all(valid_counterfactual(a) and a.injection_plan_match.eq(True).all() for a in arms.values())
    row=dict(run=first.run,rep=first.rep,B=first.B,L=first.L,S=first.S,observer=first.observer,
             counter_protocol=first.counter_protocol,peer_outputs=peer_outputs,joined_outputs=bool(donor_peer_outputs),
             bytes_pass=bool(valid_bytes),requested_bytes=first.expected,
             alone_submit_delay_ms=arms["pure_dma"].first_submit_delay_ms.iloc[0],
             joined_submit_delay_ms=arms["resident_dma"].first_submit_delay_ms.iloc[0])
    if not (peer_outputs and donor_peer_outputs and valid_bytes):return row
    for field in ("tct","itl95"):
        no_join=peers["pure_dma"][field]-peers["peer_only"][field]
        with_join=peers["resident_dma"][field]-peers["resident"][field]
        observed=no_join.notna() & with_join.notna()
        row[field+"_peers"]=int(observed.sum())
        if observed.any():
            row[field+"_alone_ms"]=no_join[observed].median()
            row[field+"_joined_ms"]=with_join[observed].median()
            row[field+"_interaction_ms"]=(with_join[observed]-no_join[observed]).median()
    duration={name:(p.end.max()-p.start.min())/1e6 for name,p in peers.items()}
    row["wave_interaction_ms"]=(duration["resident_dma"]-duration["resident"])-(duration["pure_dma"]-duration["peer_only"])
    return row

def paired():
    joins=get("joins.csv.gz");rows=[];process_stats=[]
    if len(joins):
        keys=["rep","gpu","cpu","observer","B","L","S","background"]
        model_counts=get("join_model_batches.csv")
        physical={}
        if len(model_counts):
            complete=model_counts[(model_counts.expected==model_counts.seen)&model_counts.extra.eq(0)]
            physical=complete.set_index(["run","B","L","S","arm"]).to_dict("index")
        for _,block in joins.groupby(keys):
            for m,g in block.groupby("mode"):
                arms={a:d for a,d in g.groupby("arm")}
                if "restore" not in arms:continue
                comparisons=[("restore_vs_resident","resident"),("restore_vs_split","split"),("restore_vs_peer_only","peer_only"),("mode_vs_native",None)]
                if m=="canonical":comparisons.append(("canonical_vs_mpdirect",None))
                for label,arm in comparisons:
                    a=arms["restore"]
                    ref_mode="mpdirect" if label=="canonical_vs_mpdirect" else "native"
                    b=block[(block["mode"]==ref_mode)&(block.arm=="restore")] if arm is None else arms.get(arm,pd.DataFrame())
                    if b.empty or label=="mode_vs_native" and m=="native":continue
                    pairs,exact=match_outputs(a,b)
                    expected=a.expected.iloc[0]
                    def bytesok(d,needed):
                        v=d.h2d.iloc[0]
                        return pd.notna(v) and v==needed
                    ref_expected=expected if arm in (None,"split") else 0
                    match=bytesok(a,expected) and bytesok(b,ref_expected)
                    ds=pairs[pairs.role=="donors"];peers=pairs[pairs.role=="peers"]
                    longs=ds.id.mod(2).eq(0);shorts=~longs
                    tool_to_first=(ds.start-ds.returned)/1e6+ds.ttft
                    ref_tool_to_first=(ds.start_b-ds.returned_b)/1e6+ds.ttft_b
                    after_tool=tool_to_first-ref_tool_to_first
                    donor=float((ds.end-ds.returned).min()-(ds.end_b-ds.returned_b).min())/1e6 if len(ds) else None
                    last=(float((peers.end-peers.start.min()).max())-float((peers.end_b-peers.start_b.min()).max()))/1e6 if len(peers) else None
                    item={k:a.iloc[0][k] for k in keys}
                    def model_arm(d):
                        first=d.iloc[0]
                        return physical.get((first.run,first.B,first.L,first.S,first.arm))
                    lhs,rhs=model_arm(a),model_arm(b)
                    batch_delta={}
                    if lhs and rhs and exact and match:
                        for field in ("batches","mixed","live_tokens","padded_tokens"):
                            batch_delta[field+"_delta"]=lhs[field]-rhs[field]
                        batch_delta["modeled_dense_weight_read_delta_GiB"]=batch_delta["batches_delta"]*2*DENSE_LAYER_PARAMS/2**30
                    rows.append(dict(**item,mode=m,label=label,n=len(pairs),exact=bool(exact),byte_match=bool(match),
                            expected=expected,actual=a.h2d.iloc[0],ref_expected=ref_expected,ref_actual=b.h2d.iloc[0],
                            donor_long_ttft_delta_ms=(ds.ttft-ds.ttft_b)[longs].mean(),
                            donor_short_ttft_delta_ms=(ds.ttft-ds.ttft_b)[shorts].mean(),
                            long_tool_to_first_delta_ms=after_tool[longs].mean(),short_tool_to_first_delta_ms=after_tool[shorts].mean(),
                            earliest_donor_after_tool_delta_ms=donor,peer_last_delta_ms=last,peer_p95_itl_delta_ms=(peers.itl95-peers.itl95_b).median(),
                            slower_peers=int((peers.tct>peers.tct_b).sum()),peers=len(peers),**batch_delta))
    save("join_pairs.csv",rows)
    save("policy_frontier.csv",compare_policies(rows))
    factorial=[];interactions=[]
    if len(joins):
        subset=joins[joins["mode"]=="counterfact"]
        for (run,rep,b,l,s,obs),group in subset.groupby(["run","rep","B","L","S","observer"]):
            interaction=join_dma_interaction(group)
            if interaction is not None:interactions.append(interaction)
            for name,ref in (("pure_dma","peer_only"),("resident_dma","resident"),("restore","resident_dma"),("resident","peer_only")):
                a=group[group.arm==name];base=group[group.arm==ref]
                if a.empty or base.empty:continue
                paired,exact=match_outputs(a,base)
                p=paired[paired.role=="peers"]
                factorial.append(dict(run=run,counter_protocol=a.counter_protocol.iloc[0],rep=rep,B=b,L=l,S=s,observer=obs,arm=name,ref=ref,
                    exact=bool(exact),bytes_pass=bool(valid_counterfactual(a) and valid_counterfactual(base)),
                    requested_bytes=a.expected.iloc[0],injected_bytes=a.injected.iloc[0],linked_requests=len(p),
                    connector_h2d=a.h2d.iloc[0],ref_connector_h2d=base.h2d.iloc[0],
                    peer_delta_ms=(p.tct-p.tct_b).median(),peer_itl95_delta_ms=(p.itl95-p.itl95_b).median(),
                    long_ttft_delta_ms=(paired[(paired.role=="donors")&(paired.id==0)].ttft-paired[(paired.role=="donors")&(paired.id==0)].ttft_b).mean()))
    save("factorial.csv",factorial)
    save("join_dma_interactions.csv",interactions)
    summaries=[]
    usable=[x for x in interactions if "wave_interaction_ms" in x]
    if usable:
        for (protocol,b,l,s,obs),group in pd.DataFrame(usable).groupby(["counter_protocol","B","L","S","observer"]):
            if group.rep.duplicated().any():raise ValueError("duplicate seed in DMA interaction")
            cohorts=[("all",group)]
            if protocol=="primed" and not obs and group.rep.between(5,11).any():
                cohorts.extend([("pilot",group[group.rep.isin([1,2,4])]),("followup",group[group.rep.between(5,11)])])
            for cohort,subset in cohorts:
                if subset.empty:continue
                row=dict(counter_protocol=protocol,cohort=cohort,B=b,L=l,S=s,observer=obs,processes=len(subset),
                         seeds=",".join(map(str,sorted(subset.rep))))
                for metric in ("tct_interaction_ms","itl95_interaction_ms","wave_interaction_ms"):
                    values=subset[metric].dropna() if metric in subset else []
                    row[metric+"_n"]=len(values)
                    row[metric]=np.mean(values) if len(values) else None
                    row[metric+"_low"],row[metric+"_high"]=interval(values) if len(values)>=3 else (None,None)
                summaries.append(row)
    save("join_dma_intervals.csv",summaries)
    req=get("requests.csv.gz");sessions=get("sessions.csv.gz");waves=get("waves.csv")
    wr=[]
    if len(waves):
        for (rep,b,n,g,w,obs),block in waves.groupby(["rep","B","N","gap","wait","observer"]):
            for _,x in block.iterrows():
                reference_gpu=48 if x["mode"]=="auto" else x.gpu
                peers=block[(block["mode"]=="native")&(block.gpu==reference_gpu)]
                if x["mode"]=="readnative":continue
                if x["mode"] in ("read420","ttlhigh"):peers=block[(block["mode"]=="readnative")&(block.gpu==x.gpu)]
                if peers.empty:continue
                if reference_gpu==48:peers=peers[peers.cpu==24]
                else:peers=peers[peers.cpu==4]
                if peers.empty:continue
                y=peers.iloc[0]
                if y.run==x.run:continue
                def data(z):
                    return req[(req.run==z.run)&(req.B==b)&(req.N==n)&(req.gap==g)&(req.wait==w)].sort_values(["session","arr"])
                a,c=data(x),data(y)
                left,right=verified_sequences(a),verified_sequences(c)
                ids=[v for v in left if left[v]==right.get(v)]
                sx=sessions[(sessions.run==x.run)&(sessions.B==b)&(sessions.N==n)].set_index("session")
                sy=sessions[(sessions.run==y.run)&(sessions.B==b)&(sessions.N==n)].set_index("session")
                good=sorted(set(ids)&set(sx.index)&set(sy.index));diff=(sx.loc[good,"TCT_ms"]-sy.loc[good,"TCT_ms"]) if good else pd.Series(dtype=float)
                wr.append(dict(run=x.run,ref_run=y.run,rep=rep,B=b,N=n,gap=g,wait=w,observer=obs,mode=x["mode"],gpu=x.gpu,cpu=x.cpu,ref_mode=y["mode"],ref_gpu=y.gpu,ref_cpu=y.cpu,total=x.sessions,exact_sessions=len(good),matched_tct_delta_ms=diff.median(),matched_slower=int((diff>0).sum()),
                           wave_delta_s=x.wall_s-y.wall_s,goodput_delta=x.goodput180-y.goodput180,load_delta_GiB=x.load_GiB-y.load_GiB,store_delta_GiB=x.store_GiB-y.store_GiB))
    save("agent_pairs.csv",wr)
    observer_rows=[]
    for key,g in waves.groupby(["mode","gpu","cpu","rep","B","N","gap","wait"]):
        instrumented=g[g.observer==1];normal=g[g.observer==0]
        for _,a in instrumented.iterrows():
            for _,b in normal.iterrows():
                def signatures(w):
                    subset=req[(req.run==w.run)&(req.B==w.B)&(req.N==w.N)&(req.gap==w.gap)&(req.wait==w.wait)]
                    return verified_sequences(subset)
                left,right=signatures(a),signatures(b)
                exact=sum(left[s]==right.get(s) for s in left)
                observer_rows.append(dict(zip(["mode","gpu","cpu","rep","B","N","gap","wait"],key))|
                    dict(observed_run=a.run,normal_run=b.run,matched_sessions=exact,total_sessions=a.sessions,
                         wall_change_pct=100*(a.wall_s/b.wall_s-1),observed_H2D=a.load_GiB,normal_H2D=b.load_GiB))
    save("observer_pairs.csv",observer_rows)
    if len(waves):
        for key,block in waves.groupby(["mode","gpu","cpu","B","N","gap","wait","observer"]):
            row=dict(zip(["mode","gpu","cpu","B","N","gap","wait","observer"],key))
            row.update(independent=block.rep.nunique(),sessions=block.sessions.sum(),calls=block.calls.sum())
            for col in ("wall_s","tct_p95_ms","ttft_p95_ms","load_GiB","store_GiB","output_tok_s","goodput180","max_new_GiB"):
                reps=block.groupby("rep")[col].mean().dropna();lo,hi=interval(reps);row[col]=reps.median() if len(reps) else None;row[col+"_mean"]=reps.mean() if len(reps) else None;row[col+"_low"]=lo;row[col+"_high"]=hi
            process_stats.append(row)
    save("process_intervals.csv",process_stats)
    print("controlled and agent comparisons",len(rows),len(wr))
if __name__=="__main__":paired()
