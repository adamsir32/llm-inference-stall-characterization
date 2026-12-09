"""Compare the reservation cap across the two KV layouts on the same four-way cohort."""
import json
import pandas as pd
from comparisons import interval,verified_sequences
from trace_analysis import raw,save,tables

MODES=("cascadebase","cascadecap","cascadeblock","cascadeblockcap")
SOURCES=("clients.py","relay.py","services.py","phasehooks.py","allocations.py","cascade.py","tail_page.py")


def run():
    waves=pd.read_csv(tables/"waves.csv")
    selected=waves[waves["mode"].isin(MODES)]
    if selected.empty:return
    pairs=pd.read_csv(tables/"protocol_pairs.csv")
    edges=set(zip(pairs.loc[pairs.protocol_pass,"run"],pairs.loc[pairs.protocol_pass,"ref_run"]))
    sessions=pd.read_csv(tables/"sessions.csv.gz")
    calls=pd.read_csv(tables/"requests.csv.gz",low_memory=False)
    # Sum bytes per verified later job. A page fetched twice generated traffic twice.
    revisits=pd.read_csv(tables/"revisits.csv.gz")
    linked=revisits.dropna(subset=["confirmed_job","async_alloc_evictions","other_session_async_alloc_evictions"])
    if linked.duplicated(["run","confirmed_job"]).any():
        raise ValueError("an H2D job was attributed to more than one lookup")
    proof=linked.groupby("run").agg(linked_pages=("tested","sum"),allocator_pages=("async_alloc_evictions","sum"),
        cross_session_pages=("other_session_async_alloc_evictions","sum"),checked_restore_jobs=("confirmed_job","size"))
    selected_calls=calls[calls.run.isin(selected.run)][["run","rid","session"]]
    affected=linked[linked.run.isin(selected.run) & linked.other_session_async_alloc_evictions.gt(0)]
    affected=affected.merge(selected_calls,on=["run","rid"],how="left",validate="one_to_one")
    if affected.session.isna().any():raise ValueError("confirmed reload has no Agent session")
    counts=affected.groupby("run").agg(cross_readers=("rid","nunique"),cross_sessions=("session","nunique"))
    # Only a process with checked jobs can report zero confirmed readers.
    proof=proof.join(counts).fillna({"cross_readers":0,"cross_sessions":0})
    for field in ("linked_pages","allocator_pages","cross_session_pages"):
        selected=selected.assign(**{field+"_GiB":selected.run.map(proof[field])/512})
    selected=selected.assign(checked_restore_jobs=selected.run.map(proof.checked_restore_jobs))
    for field in ("cross_readers","cross_sessions"):
        selected=selected.assign(**{field:selected.run.map(proof[field])})
    wave_metrics=("load_GiB","store_GiB","wall_s","preemptions","goodput180","new_GiB_s","max_new_GiB","evictions",
                  "linked_pages_GiB","allocator_pages_GiB","cross_session_pages_GiB","checked_restore_jobs",
                  "cross_readers","cross_sessions","calls")
    groups=[];details=[]
    for keys,part in selected.groupby(["rep","observer","B","N","gpu","cpu","gap","wait"]):
        if part["mode"].duplicated().any():raise ValueError("duplicate reservation arm in one seed")
        if set(part["mode"])!=set(MODES):continue
        arms=part.set_index("mode").loc[list(MODES)]
        runs=list(arms.run)
        base,cap,block,blockcap=runs
        paths=[raw/r/"build.json" for r in runs]
        configs=[json.loads(path.read_text()).get("source_files",{}) if path.is_file() else {} for path in paths]
        same_code=all(configs[0].get(name) and all(c.get(name)==configs[0][name] for c in configs[1:]) for name in SOURCES)
        protocol=same_code and {(cap,base),(block,base),(blockcap,block)}<=edges
        ids=dict(zip(("rep","observer","B","N","gpu","cpu","gap","wait"),keys))
        row=dict(**ids,**dict(zip(MODES,runs)),same_source_files=same_code,protocol=protocol)
        groups.append(row)
        if not protocol:continue
        # Every arm is a fresh service with a single measured closed-loop Agent wave.
        selected_sessions=[sessions[sessions.run.eq(r)].set_index("session",verify_integrity=True) for r in runs]
        expected=set(selected_sessions[0].index)
        if len(expected)!=row["B"] or any(set(df.index)!=expected for df in selected_sessions):
            raise ValueError("four-way task IDs differ")
        signatures=[verified_sequences(calls[calls.run.eq(r)]) for r in runs]
        matched=[]
        for session in sorted(expected):
            sigs=[s.get(session) for s in signatures]
            if not sigs[0] or not all(s==sigs[0] for s in sigs[1:]):continue
            if any(len(sigs[0])!=df.at[session,"requests"] for df in selected_sessions):continue
            timings=[df.at[session,"TCT_ms"] for df in selected_sessions]
            per_session=dict(**ids,session=session,calls=len(sigs[0]),
                             **dict(zip(MODES,timings)),all_passed=all(df.at[session,"success"]==True for df in selected_sessions))
            per_session["cap_layer_ms"]=timings[1]-timings[0]
            per_session["cap_block_ms"]=timings[3]-timings[2]
            per_session["interaction_ms"]=per_session["cap_block_ms"]-per_session["cap_layer_ms"]
            details.append(per_session);matched.append(per_session)
        row.update(sessions=len(expected),matched=len(matched),matched_passed=sum(v["all_passed"] for v in matched))
        for name in ("cap_layer_ms","cap_block_ms","interaction_ms"):
            row["tct_"+name]=pd.Series([v[name] for v in matched],dtype=float).median()
        for metric in wave_metrics:
            values=arms[metric].tolist()
            for mode,value in zip(MODES,values):row[mode+"_"+metric]=value
            row["cap_layer_"+metric]=values[1]-values[0]
            row["cap_block_"+metric]=values[3]-values[2]
            row["interaction_"+metric]=row["cap_block_"+metric]-row["cap_layer_"+metric]
        for mode in ("cascadecap","cascadeblockcap"):
            row[mode+"_checks"]=arms.at[mode,"byte_gate_checks"]
            row[mode+"_deferrals"]=arms.at[mode,"byte_gate_deferrals"]
    save("reservation_interactions.csv",groups)
    save("reservation_matched_sessions.csv.gz",details)
    eligible=pd.DataFrame([g for g in groups if g["protocol"]])
    summaries=[]
    if len(eligible):
        fields=["observer","B","N","gpu","cpu","gap","wait"]
        for key,g in eligible.groupby(fields):
            if g.rep.duplicated().any():raise ValueError("duplicate reservation interaction seed")
            for metric in ["interaction_"+name for name in wave_metrics]+["tct_interaction_ms"]:
                samples=g.dropna(subset=[metric])
                if samples.empty:continue
                vals=samples[metric]
                lo,hi=interval(vals) if len(vals)>=3 else (None,None)
                summaries.append(dict(zip(fields,key))|dict(metric=metric,seeds=",".join(map(str,sorted(samples.rep))),
                    processes=len(vals),positive=(vals>0).sum(),mean=vals.mean(),min=vals.min(),max=vals.max(),
                    low=lo,high=hi))
    save("reservation_intervals.csv",summaries)


if __name__=="__main__":run()
