"""Correlate naturally issued H2D jobs with CUPTI copies inside large-restore-triggered windows."""
from collections import defaultdict
from bisect import bisect_left,bisect_right
import csv
import pandas as pd
from trace_analysis import raw,tables,get,jsonl,save,union,measure,clip

def run():
    if not (tables/"restore_order.csv.gz").exists():return
    job_table=pd.read_csv(tables/"transfers.csv.gz")
    req_table=pd.read_csv(tables/"restore_order.csv.gz")
    records=[];coverage=[];attempts=[]
    for folder in sorted(raw.glob("v2-*")):
        if not (folder/"config.json").is_file() or not (folder/".verified").is_file():continue
        cfg=get(folder/"config.json")
        if cfg["mode"]!="burstprofile":continue
        jobs=job_table[(job_table.run==folder.name)&job_table.h2d.eq(1)&job_table.bytes.gt(0)]
        requests=req_table[(req_table.run==folder.name)&req_table.job_count.eq(1)].set_index("rid")
        eligible=jobs[jobs.rid.isin(requests.index)].set_index("job")
        submits=defaultdict(list)
        windows={}
        for path in folder.glob("engine-*.jsonl"):
            for event in jsonl(path):
                if event["kind"]=="submit" and event["h2d"]:
                    submits[event["job"]].append((event["start"],event["end"]))
                if event["kind"] in ("burst_open","burst_close"):
                    windows.setdefault(event["window"],{})[event["kind"]]=event
        traces=sorted(folder.glob("cupti-burst-*"))
        completed=0
        for trace in traces:
            idx=int(trace.name.split("-")[-1])
            info=next((v for v in windows.values() if v.get("burst_open",{}).get("index")==idx),{})
            if "burst_close" not in info or not all((trace/f).is_file() for f in ("anchors.csv","activities.csv")):continue
            lo=info["burst_open"]["opened"];hi=info["burst_close"]["window_end"]
            with (trace/"anchors.csv").open() as f:anchors=list(csv.DictReader(f))
            if len(anchors)<2:continue
            fastest=min(anchors,key=lambda z:int(z["hi"])-int(z["lo"]))
            offset=(int(fastest["hi"])+int(fastest["lo"]))//2-int(fastest["cupti"])
            # Allow both endpoints of every measured CPU/CUPTI clock bracket.
            uncertainty=max(abs(int(z[k])-int(z["cupti"])-offset) for z in anchors for k in ("lo","hi"))
            with (trace/"activities.csv").open() as f:
                acts=list(csv.DictReader(f))
            api=[];copies=defaultdict(list);names=defaultdict(set)
            activity={k:[] for k in ("kernel","other_h2d","d2h","other_copy","memset")}
            for a in acts:
                s,e=int(a["start"])+offset,int(a["end"])+offset
                if a["kind"] in ("driver","runtime") and "memcpy" in a["name"].lower():
                    api.append((s,e,a["corr"]))
                    names[a["corr"]].add(a["name"])
                elif a["kind"]=="copy" and a["name"]=="1":
                    copies[a["corr"]].append((s,e,int(a["bytes"])))
                    activity["other_h2d"].append((s,e))
                elif a["kind"]=="copy" and a["name"]=="2":
                    activity["d2h"].append((s,e))
                elif a["kind"]=="copy":
                    activity["other_copy"].append((s,e))
                elif a["kind"]=="kernel":
                    activity["kernel"].append((s,e))
                elif a["kind"]=="set":
                    activity["memset"].append((s,e))
            activity={key:union(spans) for key,spans in activity.items()}
            visible=union(span for spans in activity.values() for span in spans)
            api.sort();starts=[a[0] for a in api]
            matched=[];windows_seen=0;owner_ids=defaultdict(set);possible_owners=defaultdict(set);job_apis={}
            for job,spans in submits.items():
                for s,e in spans:
                    near=api[bisect_left(starts,s-uncertainty):bisect_right(starts,e+uncertainty)]
                    for a,b,corr in near:
                        # One common clock shift must put both API endpoints inside this submission.
                        if corr in copies and max(-uncertainty,s-a)<=min(uncertainty,e-b):
                            possible_owners[corr].add(job)
                found=[a for s,e in spans for a in api[bisect_left(starts,s):bisect_right(starts,e)] if a[1]<=e and a[2] in copies]
                for _,_,corr in found:owner_ids[corr].add(job)
                if job in eligible.index and all(lo<=s<=e<=hi for s,e in spans):
                    windows_seen+=1;job_apis[job]=found
            for job,found in job_apis.items():
                meta=eligible.loc[job];ids={a[2] for a in found}
                if not ids or any(len(owner_ids[c])!=1 for c in ids):continue
                pieces=[p for c in ids for p in copies[c]]
                if sum(p[2] for p in pieces)!=meta.bytes or max(p[1] for p in pieces)>hi-uncertainty:continue
                req=requests.loc[meta.rid];ranges=union((s,e) for s,e,n in pieces)
                if not ranges:continue
                first=ranges[0][0];last=ranges[-1][1]
                api_spans=union((s,e) for s,e,_ in found)
                api_start=api_spans[0][0];api_end=api_spans[-1][1]
                before=clip(api_spans,[(api_start,first)]) if first>api_start else []
                overlap={key+"_before_first_ms":measure(clip(spans,before))/1e6
                         for key,spans in activity.items()}
                visible_ns=measure(clip(visible,before))
                matched.append(dict(run=folder.name,rep=cfg["rep"],window=idx,rid=meta.rid,job=job,
                    size_class=req.size_class,bytes=int(meta.bytes),arrival=int(req.arrival),
                    submit=int(meta.start),api_start=api_start,api_end=api_end,
                    correlated_api_names=",".join(sorted(set.union(*(names[c] for c in ids)))),
                    no_alternate_h2d_owner=all(possible_owners[c]=={job} for c in ids),
                    api_correlations=len(ids),api_union_ms=measure(api_spans)/1e6,entries=int(meta.fragments),
                    list_cpu_ms=meta.list_thread_us/1000,submit_cpu_ms=meta.submit_thread_us/1000,
                    submit_wall_ms=meta.submit_wall_us/1000,api_before_first_ms=measure(before)/1e6,
                    visible_before_first_ms=visible_ns/1e6,uncovered_before_first_ms=(measure(before)-visible_ns)/1e6,
                    api_own_copy_overlap_ms=measure(clip(api_spans,ranges))/1e6,**overlap,
                    first_copy=first,last_copy=last,activities=len(pieces),copy_union_ms=measure(ranges)/1e6,
                    uncertainty_ns=uncertainty,ranges=ranges))
            longs=[r for r in matched if r["size_class"]=="long" and r["no_alternate_h2d_owner"]]
            for r in matched:
                others=[l for l in longs if l["rid"]!=r["rid"]]
                for key in ("arrival","submit","api_end"):
                    stamp=r[key]
                    r[key+"_inside_long_envelope"]=any(l["first_copy"]+uncertainty<stamp<l["last_copy"]-uncertainty for l in others)
                    r[key+"_inside_long_copy"]=any(s+uncertainty<stamp<e-uncertainty for l in others for s,e in l["ranges"])
                r["api_end_to_first_copy_us"]=(r["first_copy"]-r["api_end"])/1000
                records.append({k:v for k,v in r.items() if k!="ranges"})
            # A short request can arrive within a long copy and submit after this CUPTI window.
            # Include all single-job short restores with a host timestamp inside the window.
            shorts=requests[requests.size_class.eq("short")]
            long_ranges=union((a+uncertainty,b-uncertainty) for l in longs for a,b in l["ranges"] if b-a>2*uncertainty)
            short_counts={}
            for field in ("arrival","first_submit"):
                stamps=shorts[field]
                inside=stamps[stamps.between(lo+uncertainty,hi-uncertainty)]
                short_counts[field+"_short_stamps"]=len(inside)
                short_counts[field+"_short_in_long"]=sum(any(a<t<b for a,b in long_ranges) for t in inside)
            coverage.append(dict(run=folder.name,rep=cfg["rep"],window=idx,window_ms=(hi-lo)/1e6,**short_counts,
                eligible_jobs=windows_seen,byte_matched_jobs=len(matched),
                matched_longs=sum(r["size_class"]=="long" for r in matched),
                unambiguous_longs=len(longs),uncertainty_ns=uncertainty))
            completed+=1
        attempts.append(dict(run=folder.name,rep=cfg["rep"],service_completed=(folder/"done.json").exists(),
            observed_long_requests=int(requests.size_class.eq("long").sum()),opened_windows=len(traces),
            analyzed_windows=completed))
    save("natural_cupti_jobs.csv.gz",records);save("natural_cupti_windows.csv",coverage);save("natural_cupti_attempts.csv",attempts)

if __name__=="__main__":run()
