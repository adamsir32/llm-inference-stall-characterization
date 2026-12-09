"""Compare the ready-to-output tail of 64-byte sampled-token D2H across matched foreground trials."""
from collections import Counter
import pandas as pd
from comparisons import interval
from trace_analysis import get,jsonl,raw,save,tables


def run():
    output=pd.read_csv(tables/"critical_output.csv.gz")
    modes=("readynative","readypriority")
    arms=("native_none","native_write","priority_none","priority_write")
    data=output[output["mode"].isin(modes) & output.field.eq("sampled_token_ids") &
                output.direction.isin(["d2h","none"]) & output.host_tools.eq(0)]
    metrics={"ready":"main_to_after_us","main":"main_to_before_us","stream":"before_to_after_us","device":"device_us"}
    rows=[]
    for rep,group in data.groupby("rep"):
        if group.groupby(["mode","direction"]).ngroups!=4:continue
        row={"rep":rep};digests=[];protocols=[];quantiles={k:[] for k in metrics}
        all_checked=True
        for arm,(mode,direction) in zip(arms,((m,d) for m in modes for d in ("none","d2h"))):
            cell=group[group["mode"].eq(mode)&group.direction.eq(direction)]
            if cell.run.nunique()!=1 or cell.tag.nunique()!=1:raise ValueError("non-unique output trial")
            run_id=cell.run.iloc[0];tag=cell.tag.iloc[0];folder=raw/run_id
            cfg=get(folder/"config.json");opts=cfg["process_options"].copy()
            priority=opts.pop("PRESSURE_PRIORITY",None)
            if (priority=="1")!=(mode=="readypriority") or opts.get("PRESSURE_OUTPUT_READY")!="1":
                raise ValueError("wrong output stream protocol")
            build=get(folder/"build.json")["source_files"]
            protocols.append((cfg["args"],cfg["waves"],opts,get(folder/"runtime.json"),
                              [build[k] for k in ("foreground.py","services.py","iohooks.py","sitecustomize.py")]))
            trials=[w for path in folder.glob("wave-*/foreground.jsonl") for w in jsonl(path) if w["tag"]==tag]
            if len(trials)!=1:raise ValueError("ambiguous foreground trial")
            trial=trials[0];requests=trial["requests"]
            if (trial["B"],trial["tools"],trial["direction"])!=(8,0,direction) or len(requests)!=8:
                raise ValueError("wrong foreground shape")
            sig=[]
            for slot,q in enumerate(requests):
                if q["id"]!=f"{tag}-p{slot}" or len(q["tokens"])!=64 or not q["sha"]:
                    raise ValueError("incomplete foreground sequence")
                sig.append((q["sha"],tuple(q["tokens"])))
            digests.append(sig)
            expected=cell.writeback_expected_bytes.unique()
            if len(expected)!=1:raise ValueError("inconsistent writeback window")
            row[arm+"_run"]=run_id;row[arm+"_tag"]=tag;row[arm+"_bytes"]=expected[0]
            # Eight int64 token IDs. Early partial batches have a different message size.
            full=cell[cell.bytes.eq(64)].dropna(subset=list(metrics.values()))
            row[arm+"_count"]=len(full)
            all_checked &= bool(cell.writeback_match.all() and len(full) and
                                (cell.bytes.eq(64).sum()==len(full)) and (expected[0]>0)==(direction=="d2h"))
            raw_io=[e for path in folder.glob("io-*.jsonl") for e in jsonl(path) if e.get("tag")==tag]
            submitted=Counter()
            for e in raw_io:
                if e["kind"]=="injected" and e["step"]<=20:submitted[e["d"]]+=e["bytes"]
            if submitted["h2d"] or submitted["d2h"]!=expected[0]:raise ValueError("unexpected injected traffic")
            samples=[e for e in raw_io if e["kind"]=="byte_sample"]
            all_checked &= all(e["ok"] for e in samples) and (any(e["d"]=="d2h" for e in samples)==(direction=="d2h"))
            for name,col in metrics.items():
                value=full[col].quantile(.95)
                row[arm+"_"+name]=value;quantiles[name].append(value)
        row["protocol"]=all(v==protocols[0] for v in protocols)
        row["exact_slots"]=sum(len(set(v))==1 for v in zip(*digests))
        row["equal_writes"]=row["native_write_bytes"]==row["priority_write_bytes"]
        row["matched"]=row["protocol"] and row["exact_slots"]==8 and row["equal_writes"] and all_checked
        for name,(n,nw,p,pw) in quantiles.items():
            row["native_delta_"+name]=nw-n;row["priority_delta_"+name]=pw-p
            row["interaction_"+name]=(pw-p)-(nw-n)
        rows.append(row)
    save("output_interactions.csv",rows)
    good=pd.DataFrame([v for v in rows if v["matched"]])
    if good.empty:return
    summary=[]
    for metric in ("ready","main","stream","device"):
        for contrast in ("native_delta","priority_delta","interaction"):
            values=good[contrast+"_"+metric]
            lo,hi=interval(values) if len(values)>=3 else (None,None)
            summary.append(dict(metric=metric,contrast=contrast,seeds=",".join(map(str,good.rep)),process_pairs=len(values),
                mean_us=values.mean(),min_us=values.min(),max_us=values.max(),low_us=lo,high_us=hi))
    save("output_intervals.csv",summary)


if __name__=="__main__":run()
