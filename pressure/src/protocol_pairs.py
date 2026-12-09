"""Audit model arguments, preceding cold waves and relay settings before attributing policy effects."""
from functools import lru_cache
import hashlib
import json
import tarfile

import pandas as pd
from comparisons import interval, verified_sequences
from trace_analysis import raw, root, save, tables


@lru_cache(None)
def configuration(run):
    folder=raw/run
    config=json.loads((folder/"config.json").read_text())
    build=folder/"build.json"
    source=json.loads(build.read_text())["source_id"] if build.exists() else None
    return config,source


@lru_cache(None)
def relay_limit(source,mode):
    if not source:return None
    bundle=root/"raw/sources"/(source+".tar.gz")
    with tarfile.open(bundle) as archive:
        services=archive.extractfile("src/services.py").read()
        relay=archive.extractfile("src/relay.py").read()
    if b'if mode!="relay100":px["PRESSURE_WIDE_RELAY"]="1"' in services and b"TCPConnector(limit=512)" in relay:
        return 100 if mode=="relay100" else 512
    return None


def protocol(row,wave,ignored):
    cfg,source=configuration(row.run)
    args=cfg["args"].copy()
    length=int(args[args.index("--max-model-len")+1])
    for opt in ignored:
        if opt in args:
            i=args.index(opt)
            del args[i:i+2]
    options=cfg.get("process_options",{})
    if wave[1] in (-1,-4):
        limit,keepalive="direct","direct"
    else:
        limit=options.get("relay_connection_limit")
        if limit is None:limit=relay_limit(source,cfg["mode"])
        keepalive=options.get("relay_keepalive_seconds","aiohttp_default")
    prefix=cfg["waves"][:cfg["waves"].index(wave)]
    return dict(length=length,args=hashlib.sha256(json.dumps(args).encode()).hexdigest(),
                prefix=prefix,limit=limit,keepalive=keepalive)


def run():
    waves=pd.read_csv(tables/"waves.csv")
    requests=pd.read_csv(tables/"requests.csv.gz",low_memory=False)
    sessions=pd.read_csv(tables/"sessions.csv.gz")
    pairs=pd.read_csv(tables/"agent_pairs.csv")
    layout_file=root/"raw/layout-selection.json"
    selected={"v2-"+r["attempt"]:r["gpu_layout"] for r in json.loads(layout_file.read_text())} if layout_file.exists() else {}
    records=[]
    source_sessions=[]
    intended={"hot2":("service48",["--kv-transfer-config"]),"hot3":("readnative",["--kv-transfer-config"]),
              "hot2solo":("readnative",["--kv-transfer-config"]),"hotcap":("hot2solo",[]),
              "auto":("service48",["--kv-cache-memory-bytes"]),"read420":("readnative",[]),"ttlhigh":("readnative",[]),
              "blockmajor":("readnative",[]),"canonical":("mpdirect",["--kv-transfer-config"]),
              "cascadecap":("cascadebase",[]),"cascadeblock":("cascadebase",[]),"cascadeblockcap":("cascadeblock",[]),
              "taillocal":("cascadebase",[]),
              "gpumatched":("service48",["--kv-offloading-size","--kv-offloading-backend"])}
    for _,x in waves.iterrows():
        mode=x["mode"]
        if mode not in intended:continue
        wave=[int(x[k]) for k in ("B","N","gap","wait")]
        ref,ignored=intended[mode]
        if mode=="gpumatched" and x.N==-4:ref="native"
        config,_=configuration(x.run)
        if mode in ("auto","gpumatched") and x.N!=-4 and config.get("process_options",{}).get("replay_from"):ref="service48repair"
        if mode=="ttlhigh" and config.get("process_options",{}).get("replay_from"):ref="readnativerepair"
        reference_gpu=48 if mode=="auto" else x.gpu
        reference_cpu=24 if mode=="gpumatched" else x.cpu
        same=waves[(waves.rep==x.rep)&(waves.observer==x.observer)&(waves.B==x.B)&(waves.N==x.N)
                   &(waves.gap==x.gap)&(waves.wait==x.wait)&(waves.gpu==reference_gpu)&(waves.cpu==reference_cpu)]
        refs=same[same["mode"]==ref]
        # Keep the prior published reference visible with the same audit, even if the matched arm is pending.
        legacy=pairs[(pairs.run==x.run)&(pairs.B==x.B)&(pairs.N==x.N)&(pairs.gap==x.gap)&(pairs.wait==x.wait)]
        refs=pd.concat([refs,same[same.run.isin(legacy.ref_run)]]).drop_duplicates(subset="run")
        for _,y in refs.iterrows():
            a,b=protocol(x,wave,ignored),protocol(y,wave,ignored)
            mismatch=[k for k in a if a[k]!=b[k] or a[k] is None]
            left_options=config.get("process_options",{})
            right_options=configuration(y.run)[0].get("process_options",{})
            ttl_enabled=left_options.get("PRESSURE_TTL")=="1"
            ref_ttl=right_options.get("PRESSURE_TTL")=="1"
            read_timeout=left_options.get("model_client_read_timeout","workflow_default")
            ref_timeout=right_options.get("model_client_read_timeout","workflow_default")
            if mode in ("ttlhigh","read420"):
                if ttl_enabled!=(mode=="ttlhigh") or ref_ttl:mismatch.append("ttl_flag")
                expected_timeout=420 if mode=="read420" else "workflow_default"
                if read_timeout!=expected_timeout or ref_timeout!="workflow_default":mismatch.append("client_read_timeout")
                for flag in ("PRESSURE_CASCADE","PRESSURE_REUSE_EVICTIONS"):
                    if left_options.get(flag)!=right_options.get(flag):mismatch.append(flag)
            if mode in ("blockmajor","canonical","gpumatched"):
                expected="BLHNC" if mode=="blockmajor" else "LBHNC"
                if selected.get(x.run)!=expected or selected.get(y.run)!="LBHNC":mismatch.append("observed_gpu_layout")
            if mode=="gpumatched" and x.N==-4:
                paths=[raw/run_id/"build.json" for run_id in (x.run,y.run)]
                manifests=[json.loads(path.read_text()).get("source_files",{}) if path.exists() else {}
                           for path in paths]
                for filename in ("clients.py","source_agent.py","source_eval.py"):
                    if not manifests[0].get(filename) or manifests[0][filename]!=manifests[1].get(filename):
                        mismatch.append(filename)
            if mode.startswith("cascade") or mode=="taillocal":
                for row_id,options in ((x,left_options),(y,right_options)):
                    policy=row_id["mode"]
                    layout="BLHNC" if policy.startswith("cascadeblock") else "LBHNC"
                    cap=policy in ("cascadecap","cascadeblockcap")
                    if selected.get(row_id.run)!=layout:mismatch.append("observed_gpu_layout")
                    if options.get("PRESSURE_TAIL_PAGE")!=("local" if policy=="taillocal" else "native"):mismatch.append("tail_lookup_policy")
                    if options.get("PRESSURE_RESERVED_LIMIT")!=(str(2**31) if cap else None):mismatch.append("reservation_cap")
                    if options.get("PRESSURE_ONLY_NEW")!=("1" if cap else None):mismatch.append("new_pages_only")
                    if any(options.get(f)!=("1" if row_id.observer else None) for f in ("PRESSURE_CASCADE","PRESSURE_REUSE_EVICTIONS")):mismatch.append("eviction_observer")
            valid=(y["mode"]==ref and not mismatch)
            row=dict(run=x.run,ref_run=y.run,mode=mode,ref_mode=y["mode"],rep=x.rep,B=x.B,N=x.N,gap=x.gap,
                     wait=x.wait,observer=x.observer,planned_reference=ref,protocol_pass=valid,
                     differences=",".join(mismatch),gpu_layout=selected.get(x.run),ref_gpu_layout=selected.get(y.run),
                     max_model_len=a["length"],ref_max_model_len=b["length"],
                     args_sha=a["args"],ref_args_sha=b["args"],prior_waves=json.dumps(a["prefix"]),
                     ttl_enabled=ttl_enabled,ref_ttl_enabled=ref_ttl,client_read_timeout=read_timeout,ref_client_read_timeout=ref_timeout,
                     ref_prior_waves=json.dumps(b["prefix"]),relay_limit=a["limit"],ref_relay_limit=b["limit"],
                     keepalive=a["keepalive"],ref_keepalive=b["keepalive"],passed=x.passed,ref_passed=y.passed,
                     sessions=x.sessions,calls=x.calls,ref_calls=y.calls,load_GiB=x.load_GiB,ref_load_GiB=y.load_GiB,
                     store_GiB=x.store_GiB,ref_store_GiB=y.store_GiB,goodput180=x.goodput180,ref_goodput180=y.goodput180)
            if mode=="gpumatched":
                if "--kv-offloading-size" in config["args"] or any(pd.notna(v) and v!=0 for v in (x.store_GiB,x.load_GiB)):
                    raise ValueError("GPU-only reference configured or counted CPU KV transfers")
                row.update(load_GiB=0.,store_GiB=0.)
            if valid:
                def subset(df,trial):
                    return df[(df.run==trial)&(df.B==x.B)&(df.N==x.N)&(df.gap==x.gap)&(df.wait==x.wait)]
                left=verified_sequences(subset(requests,x.run))
                right=verified_sequences(subset(requests,y.run))
                ids=[s for s in left if left[s]==right.get(s)]
                lhs=subset(sessions,x.run).set_index("session")
                rhs=subset(sessions,y.run).set_index("session")
                assert set(ids)<=set(lhs.index)&set(rhs.index)
                delta=lhs.loc[ids,"TCT_ms"]-rhs.loc[ids,"TCT_ms"]
                row.update(matched=len(ids),tct_delta_ms=delta.median(),matched_slower=int((delta>0).sum()))
                if mode=="gpumatched" and x.N==-4 and y["mode"]=="native":
                    if set(lhs.index)!=set(rhs.index) or len(lhs)!=len(rhs) or len(lhs)!=x.B:
                        raise ValueError("structured source arms have different session identities")
                    for sid in lhs.index:
                        gpu,native=lhs.loc[sid],rhs.loc[sid]
                        if pd.isna(gpu.success) or pd.isna(native.success):
                            raise ValueError("structured source session missing semantic result")
                        source_sessions.append(dict(gpu_run=x.run,native_run=y.run,rep=x.rep,B=x.B,
                            gap=x.gap,wait=x.wait,observer=x.observer,session=sid,exact=sid in ids,
                            gpu_requests=gpu.requests,native_requests=native.requests,
                            gpu_success=gpu.success,native_success=native.success,
                            gpu_tct_ms=gpu.TCT_ms,native_tct_ms=native.TCT_ms))
            records.append(row)
    save("protocol_pairs.csv",records)
    save("source_slo_sessions.csv.gz",source_sessions)
    strict=pd.DataFrame([r for r in records if r["protocol_pass"]])
    summaries=[]
    if len(strict):
        strict["h2d_delta_GiB"]=strict.load_GiB-strict.ref_load_GiB
        strict["d2h_delta_GiB"]=strict.store_GiB-strict.ref_store_GiB
        strict["goodput_delta"]=strict.goodput180-strict.ref_goodput180
        keys=["mode","ref_mode","B","N","gap","wait","observer"]
        for key,group in strict.groupby(keys):
            if group.rep.duplicated().any():
                raise ValueError("more than one accepted process pair for the same seed and protocol")
            summary=dict(zip(keys,key),seeds=len(group),matched=group.matched.sum(),sessions=group.sessions.sum())
            for metric in ("h2d_delta_GiB","d2h_delta_GiB","goodput_delta","tct_delta_ms"):
                values=group[metric].dropna()
                low,high=interval(values)
                summary.update({metric+"_seeds":len(values),metric+"_mean":values.mean(),
                                metric+"_low":low,metric+"_high":high})
            summaries.append(summary)
    save("protocol_intervals.csv",summaries)
    print("configuration-matched and audited policy pairs",sum(r["protocol_pass"] for r in records),len(records))


if __name__=="__main__":run()
