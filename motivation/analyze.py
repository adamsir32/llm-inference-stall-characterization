"""Aggregate all public observations. Percentiles use NumPy linear interpolation."""
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw";TAB=ROOT/"tables";FIG=ROOT/"figures"
TAB.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
def read(p):
    opener=gzip.open if str(p).endswith(".gz") else open
    with opener(p,"rt",encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(p,rows):
    if not rows:return
    with (TAB/p).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def group(rows,fields):
    g=defaultdict(list)
    for row in rows:g[tuple(row[k] for k in fields)].append(row)
    return g
def stats(vals):
    a=np.asarray(vals,dtype=float);a=a[np.isfinite(a)]
    if not len(a):return dict(n_finite=0,median=None,p95=None,iqr=None,minimum=None,maximum=None)
    q=np.percentile(a,[0,25,50,75,95,100])
    return dict(n_finite=len(a),median=q[2],p95=q[4],iqr=q[3]-q[1],minimum=q[0],maximum=q[-1])
def summarize(rows,keys,metrics):
    out=[]
    for k,g in group(rows,keys).items():
        for m in metrics:
            out.append(dict(**dict(zip(keys,k)),metric=m,n=len(g),**stats([float(x[m]) for x in g if x[m] not in ("",None)])))
    return out
def wilson(k,n):
    p=k/n;z=1.95996398454;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;d=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,mid-d),min(1,mid+d)
def save(name):
    plt.tight_layout();plt.savefig(FIG/name,dpi=165,bbox_inches="tight");plt.close()
def base():
    waves=read(RAW/"d_vllm_waves.csv")
    write("d_vllm.csv",summarize(waves,["precision","batch","length"],["wave_ms","ttft_ms","tpot_ms"]))
    fam=read(RAW/"d_phase.csv")
    write("d_phase.csv",summarize(fam,["model","phase","family"],["device_ms","share_phase_device"]))
    write("d_counters.csv",summarize(read(RAW/"d_forward.csv"),["model","phase"],["dram_read","dram_write","bf16_tensor_ops","fp8_tensor_ops","tensor_active","rated_BW_pct"]))
    write("d_bounds.csv",summarize(read(RAW/"d_bounds.csv"),["model","target"],["exclusive_pct","optimistic_ceiling"]))
    fig,ax=plt.subplots(figsize=(8.2,3.1))
    keys=[("llama","prefill"),("fp8","prefill"),("llama","decode"),("fp8","decode")]
    colors=["#286288","#d37a32","#42a698","#bac5ce"]
    left=np.zeros(4)
    for lab,col in zip(["dense GEMM","quantize/scale","attention","other"],colors):
        y=[]
        for m,phase in keys:
            src=[r for r in fam if r["model"]==m and r["phase"]==phase]
            per=[sum(float(r["share_phase_device"]) for r in src if r["block"]==str(i) and (r["family"]==lab if lab!="other" else r["family"] not in ("dense GEMM","quantize/scale","attention"))) for i in range(3)]
            y.append(np.mean(per))
        ax.barh(range(4),y,left=left,label=lab,color=col);left+=y
    ax.set_yticks(range(4),["BF16 prefill","FP8 prefill","BF16 decode","FP8 decode"]);ax.invert_yaxis();ax.set_xlabel("Share of phase device activity (%) · 3 process blocks");ax.legend(ncol=4,loc="lower center",bbox_to_anchor=(.5,1),frameon=False)
    save("d_phase.png")

def cache():
    for filename in ["c_trace","c_budget"]:
        rows=read(RAW/(filename+".csv.gz"))
        for x in rows:x["source"]="controlled" if x["session"].startswith("synthetic") else "agent"
        keys=["source","slots","policy","interval"]+(["total_budget_mib"] if filename=="c_budget" else [])
        out=[];per=[]
        for key,g in group(rows,keys).items():
            known=sum(int(r["known_shared"]) for r in g)
            def total(k):return sum(int(r[k]) for r in g)
            def pct(k,q):return float(np.percentile([int(r[k]) for r in g],q))
            out.append(dict(**dict(zip(keys,key)),n=len(g),token_reuse=total("hit_tokens")/known,kv_ceiling=total("available_kv_prefix")/known,fraction_of_resident=total("hit_tokens")/max(1,total("available_kv_prefix")),request_hit=total("hit")/len(g),remaining_p50=pct("remaining_model_tokens",50),remaining_p95=pct("remaining_model_tokens",95),remaining_iqr=pct("remaining_model_tokens",75)-pct("remaining_model_tokens",25),
                            replay_tokens=total("recurrent_replay_tokens"),save_gib=total("save_bytes")/2**30,restore_gib=total("restore_bytes")/2**30,replay_gib=total("replay_bytes")/2**30,
                            kv_max_gib=max(int(r["retained_kv_bytes"]) for r in g)/2**30,aux_max_mib=max(int(r["aux_peak_bytes"]) for r in g)/2**20))
            for session,rr in group(g,["session"]).items():
                den=sum(int(r["known_shared"]) for r in rr)
                per.append(dict(**dict(zip(keys,key)),session=session[0],n=len(rr),token_reuse=sum(int(r["hit_tokens"]) for r in rr)/max(den,1),mean_remaining=np.mean([int(r["remaining_model_tokens"]) for r in rr])))
        write(filename+".csv",out);write(filename+"_sessions.csv",per)
    data=read(TAB/"c_budget.csv")
    fig,ax=plt.subplots(figsize=(7.3,3.2))
    for policy,color in zip(["junction_online","fixed","buffer","joint_junction_online","joint_fixed"],["#276988","#d0843a","#359286","#5c4475","#a35158"]):
        pts=sorted((int(r["total_budget_mib"]),100*float(r["token_reuse"])) for r in data if r["policy"]==policy and r["slots"]=="8")
        ax.plot([x for x,y in pts],[y for x,y in pts],"o-",label=policy.replace("_"," "),color=color)
    ax.set_xscale("log",base=2);ax.set_xticks([512,2048,8192],["512 MiB","2 GiB","8 GiB"]);ax.set_xlabel("Combined retained KV and checkpoint budget");ax.set_ylabel("Reusable prefix tokens served (%)");ax.set_ylim(0,103);ax.grid(axis="y",alpha=.25);ax.legend(frameon=False)
    save("c_budget.png")
def faults():
    rows=read(RAW/"b_faults.csv");out=[]
    for k,g in group(rows,["format","side","bits","field"]).items():
        n=len(g);sev=sum(int(r["severe"]) for r in g);lo,hi=wilson(sev,n)
        s=stats([r["relative_l2"] for r in g])
        out.append(dict(format=k[0],side=k[1],bits=k[2],field=k[3],n=n,severe=sev,severe_pct=100*sev/n,ci95_low_pct=100*lo,ci95_high_pct=100*hi,
            valid_l2=s["n_finite"],median_l2=s["median"],p95_l2=s["p95"],iqr_l2=s["iqr"],median_changed=np.median([int(r["changed_values"]) for r in g]),
            top1_flip_pct=100*sum(int(r["top1_changes"]) for r in g)/(4*n),accuracy_pct=100*np.mean([float(r["accuracy"]) for r in g]),paired_accuracy_delta_pp=100*np.mean([float(r["accuracy"])-float(r["clean_accuracy"]) for r in g]),
            nonfinite_tokens=sum(int(r["nonfinite_tokens"]) for r in g),p95_outlier_frac=np.percentile([float(r["outlier_frac"]) for r in g],95),
            median_kl=stats([float(r["kl"]) for r in g if r["kl"]])["median"],p95_kl=stats([float(r["kl"]) for r in g if r["kl"]])["p95"],
            scale_parity=sum(int(r["detect_scale_parity"]) for r in g)/n,block_parity=sum(int(r["detect_block_parity"]) for r in g)/n))
    write("b_fault.csv",out)
    selected=[r for r in out if r["bits"]=="1" and not r["field"].startswith("tensor_")]
    fig,ax=plt.subplots(figsize=(9,3.7))
    for i,r in enumerate(selected):
        val=r["severe_pct"]
        ax.bar(i,val,color={"data":"#5683a5","scale_exp":"#c67438","scale_mant":"#4d9b89"}[r["field"]])
        ax.vlines(i,r["ci95_low_pct"],r["ci95_high_pct"],colors="#323c45",linewidth=1.3)
    ax.set_xticks(range(len(selected)),[r["format"].upper()+" "+r["side"][0].upper()+"\n"+r["field"].replace("scale_","") for r in selected]);ax.set_ylabel("Severe trials (%) · Wilson 95% interval");ax.grid(axis="y",alpha=.2);save("b_fault.png")
def device():
    configs=[("d_chain","mlp",["phase","arm"]),("d_attention","attention",["phase","arm"]),("d_residency","residency",["precision","tokens","arm"]),("d_reduction","reduction",["tokens","arm"]),("c_device","gdn",["tokens","arm"]),("c_device","copies",["arm"])]
    for lab,f,keys in configs:
        p=RAW/lab/(f+".csv")
        if p.exists():
            samples=[dict(process=src.parent.name,**r) for src in [p,*sorted(RAW.glob(lab+"_repeat_*/"+f+".csv"))] for r in read(src)]
            write(f+".csv",summarize(samples,keys,["us"]))
            write(f+"_process.csv",summarize(samples,["process",*keys],["us"]))
    for prefix,keys,metrics in [("d_engine",["arm","batch","length"],["wave_ms","ttft_ms","tpot_ms"]),("c_engine",["arm","length","fork","fan","scenario"],["ms","cached_tokens"])]:
        rows=[dict(process=p.parent.name,**r) for p in sorted(RAW.glob(prefix+"_*/engine.csv")) for r in read(p)]
        if rows:
            write(prefix+".csv",summarize(rows,keys,metrics))
            write(prefix+"_process.csv",summarize(rows,["process",*keys],metrics))
    agents=[]
    for p in sorted(RAW.glob("c_*/agent.csv")):
        rs=read(p)
        if len(rs)!=75:continue  # Incomplete attempts remain in raw and the process audit.
        for r in rs:
            assert r["cached_tokens"] not in ("",None),p
            agents.append(dict(**r,stage="initial" if r["request"]=="0" else "followup",process=p.parent.name))
    if agents:
        write("agent_engine.csv",summarize(agents,["arm","stage"],["ms","cached_tokens"]))
        write("agent_engine_session.csv",summarize(agents,["arm","stage","session"],["ms","cached_tokens"]))
        out=[]
        for key,rs in group(agents,["rep","session","request"]).items():
            assert len({r["input_sha"] for r in rs})==1
            baseline={r["arm"]:r for r in rs}
            for r in rs:
                reference=baseline.get("sg_restart" if r["arm"].startswith("sg_") else "restart")
                if reference:
                    out.append(dict(rep=key[0],session=key[1],request=key[2],arm=r["arm"],speed_ratio=float(reference["ms"])/float(r["ms"]),same_output=r["output_id"]==reference["output_id"]))
        write("agent_pairs.csv",out)
        fig,ax=plt.subplots(figsize=(8.2,3.3))
        names=[];med=[];p95=[]
        for key,rs in group([r for r in agents if r["stage"]=="followup"],["arm"]).items():
            names.append(key[0]);ms=[float(r["ms"]) for r in rs];med.append(np.median(ms));p95.append(np.percentile(ms,95))
        ax.bar(names,med,color="#386d8a",label="Median");ax.scatter(names,p95,color="#c57637",label="P95",zorder=3)
        display={"aligned":"vLLM\naligned","restart":"vLLM\nrestart","sg_int8":"SGLang\nINT8","sg_restart":"SGLang\nrestart","sg_unified":"SGLang\nunified","sg_unified_s16":"SGLang\n16 slots","sg_unified_s64":"SGLang\n64 slots"}
        ax.set_xticks(range(len(names)),[display.get(x,x) for x in names])
        ax.set_ylabel("Follow-up time to first token (ms)");ax.grid(axis="y",alpha=.2);ax.legend(frameon=False);save("c_engine.png")
    if (TAB/"mlp.csv").is_file():
        data=read(TAB/"mlp.csv");fig,ax=plt.subplots(figsize=(8.2,3.5))
        phases=["decode_b1","decode_b16","prefill_128","prefill_512"]
        for k,col in zip(["bf16_fused","fp8_separate","fp8_two_fusions","fp8_two_fusions_cached"],["#386d8a","#c57637","#409787","#83688c"]):
            vals=[next(float(r["median"]) for r in data if r["phase"]==phase and r["arm"]==k) for phase in phases]
            label={"bf16_fused":"BF16 fused","fp8_separate":"FP8 separate quantization","fp8_two_fusions":"FP8 fused quantization","fp8_two_fusions_cached":"FP8 precomputed intermediates"}[k]
            ax.plot(range(4),vals,"o-",label=label,color=col)
        ax.set_xticks(range(4),["Decode B1","Decode B16","Prefill 128","Prefill 512"]);ax.set_ylabel("MLP chain time (µs)");ax.legend(ncol=2,frameon=False);ax.grid(axis="y",alpha=.2);save("d_chain.png")
if __name__=="__main__":
    base();cache();faults();device()
