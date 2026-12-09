"""Audit requests missing exactly the aligned final prompt page and their completed native transfers."""
from collections import defaultdict
import pandas as pd
from trace_analysis import raw,tables,jsonl,rid


def run():
    requests=pd.read_csv(tables/"requests.csv.gz",low_memory=False)
    boundary=requests[requests.observer.eq(1) & requests.prompt.gt(16) & requests.prompt.mod(16).eq(0)
                      & requests.local.eq(requests.prompt-16)].copy()
    if boundary.empty:return
    transfers=pd.read_csv(tables/"transfers.csv.gz")
    loads=transfers[transfers.h2d.eq(1) & transfers.rid.notna()].copy()
    loads["checked"]=loads.polled.notna() & loads.bytes.eq(loads.polled_bytes)
    per=loads.groupby(["run","rid"],as_index=False).agg(job_count=("job","size"),worker_checked=("checked","sum"),submitted_bytes=("bytes","sum"))
    rows=boundary.merge(per,on=["run","rid"],how="left",validate="one_to_one")
    for column in ("job_count","worker_checked","submitted_bytes"):rows[column]=rows[column].fillna(0).astype(int)
    rows["verified_page"]=rows.external.eq(16) & rows.job_count.eq(1) & rows.worker_checked.eq(1) & rows.submitted_bytes.eq(2**21)
    marks=[]
    instrumented=rows[rows["mode"].isin(["cascadebase","cascadecap","cascadeblock","cascadeblockcap","taillocal"])]
    for tag,group in instrumented.groupby("run"):
        wanted=set(group.rid);by_request=defaultdict(list)
        for path in (raw/tag).glob("engine-*.jsonl"):
            for event in jsonl(path):
                if event["kind"] not in ("lookup","tail_page_lookup"):continue
                key=rid(event["rid"])
                if key in wanted:by_request[key].append(event)
        for key,events in by_request.items():
            queries=[e for e in events if e["kind"]=="lookup" and e.get("external_tokens") is not None]
            if not queries:continue
            first=min(queries,key=lambda e:e["start"])
            inner=[e for e in events if e["kind"]=="tail_page_lookup" and first["start"]<=e["t"]<=first["end"]]
            if len(inner)!=1:continue
            event=inner[0]
            if event["external"]!=first["external_tokens"]:raise ValueError("inner and scheduler tail lookup disagree")
            marks.append(dict(run=tag,rid=key,local_policy=event["selected_local"],used_cap=event["used_cap"]))
    marks=pd.DataFrame(marks,columns=["run","rid","local_policy","used_cap"])
    rows=rows.merge(marks,on=["run","rid"],how="left",validate="one_to_one")
    fields=["run","rep","mode","gpu","cpu","B","N","gap","wait","session","rid","prompt","local","external","final_usage",
            "job_count","worker_checked","submitted_bytes","verified_page","local_policy","used_cap"]
    rows[fields].to_csv(tables/"tail_boundary.csv.gz",index=False)


if __name__=="__main__":run()
