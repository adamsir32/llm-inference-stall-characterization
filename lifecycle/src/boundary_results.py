"""Separate align-to-page recoveries on repeated LATS requests from tool-return recoveries."""
import csv,gzip,json
from collections import defaultdict
from pathlib import Path
from statistics import median,mean,stdev
root=Path(__file__).resolve().parents[1];tables=root/"tables"
def read(name):
    p=tables/name
    if not p.exists():return []
    with (gzip.open if p.suffix==".gz" else open)(p,"rt",encoding="utf8") as f:return list(csv.DictReader(f))
def save(name,rows):
    if rows:
        with (tables/name).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def fmt(x):return "—" if x is None else f"{x:.2f}"
def tab(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","|"+"|".join(["---"]*len(head))+"|",*["| "+" | ".join(map(str,r))+" |" for r in rows]])
ref=[r for r in read("live_requests.csv.gz") if r["run"].startswith("reference-") and r["source_observed"]=="True"]
if not ref:raise SystemExit()
ss=[r for r in read("live_sessions.csv.gz") if r["run"].startswith("reference-")]
restored=[r for r in ref if int(r["restore_jobs"] or 0)>0]
jobs=[r for r in read("agent_restore_jobs.csv") if r["setting"].startswith("reference-")]
rows=[]
for target in sorted({int(r["wave"].split("ctx")[1]) for r in ref}):
    v=[r for r in ref if r["wave"].endswith("ctx"+str(target))]
    hit=[r for r in v if int(r["restore_jobs"] or 0)>0]
    rows.append(dict(target=target,linked=len(v),aligned=sum(int(r["prompt_tokens"])%16==0 for r in v),loaded=len(hit),
               loaded_aligned=sum(int(r["prompt_tokens"])%16==0 for r in hit),aligned_loaded_last16=sum(int(r["prompt_tokens"])-int(r["local_tokens"])==16 and int(r["external_tokens"])==16 for r in hit),
               temporal_returns=sum(r["temporal_return"]=="True" for r in v),returns_loaded=sum(r["temporal_return"]=="True" for r in hit),
               lats_loaded=sum(r["agent"]=="lats" for r in hit)))
save("reference_boundary.csv",rows)
only_lats=[r for r in ss if r["agent"]=="lats"]
frac=lambda v:100*sum(float(r["async_worker_to_admit_union_ms"]) for r in v)/sum(float(r["tct_ms"]) for r in v)
blocks=sum(int(j["bytes"]) for j in jobs)/2**20
s=f"""## 长上下文 LATS 的末页恢复

四路真实 Agent 加固定参考材料后，{len(ref)} 个有来源记录的模型请求中出现 {len(restored)} 次加载，总量 {blocks:,.0f} MiB。{sum(r["agent"]=="lats" for r in restored)} 次来自 LATS；{sum(r["temporal_return"]=="True" for r in restored)} 次属于直接按时间关联的工具返回。按服务、波次和会话分组，这些调用只包含 {len(set((r["run"],r["wave"],r["sid"],r["prompt_sha"]) for r in restored))} 种请求体摘要。频繁的分支内重复调用可以造成显著加载次数，即使以工具返回为分母的发生率为零。

"""+tab(["首请求目标","可追踪调用","长度为 16 的倍数","实际加载","GPU 命中至 N−16 且 CPU 补 16","工具返回候选","其中加载"],[[r[k] for k in ("target","linked","aligned","loaded","aligned_loaded_last16","temporal_returns","returns_loaded")] for r in rows])+f"""

装机版本的 `Request.get_max_cache_hit_length` 将本地查找上限限制为 N−1，以重算最后一个 token 的 logits。GPU 按 16-token 页匹配。当 N 位于页边界时，本地命中止于 N−16；外部连接器仍可报出一整页。实测每次加载均为 2 MiB。精确对齐只是条件，同样对齐但没有外部命中的调用也保留在分母。以上是加长上下文后的真实工作流，对自然短提示单列统计。

在这些长上下文 LATS 会话中，异步加载到准入的会话内区间并集占累计 TCT 的 {frac(only_lats):.2f}%，全部长上下文工作流合计为 {frac(ss):.2f}%。并行分支仍可能推进，上述比例是固定轨迹中消除整段等待的宽松上限。[条件发生率](tables/reference_boundary.csv) · [逐请求来源](tables/live_requests.csv.gz) · [逐次加载](tables/agent_restore_jobs.csv)

"""
trials=[]
for file in (root/"raw").glob("alignment-*/*/alignment.jsonl"):
    tag=file.parent.parent.name
    for line in file.open():
        r=json.loads(line);req=r["request"];metric="vllm:kv_offload_load_bytes_total"
        delta=r["after"][metric]-r["before"][metric] if metric in r["after"] and metric in r["before"] else None
        trials.append(dict(run=tag,mode=r["mode"],observe=int(tag.endswith("obs1")),rep=r["rep"],length=r["length"],trial=r["trial"],
            load_bytes=delta,ttft_ms=(req["pub"][0][1]-req["arr"])/1e6,tct_ms=(req["end"]-req["arr"])/1e6,output=req["sha"],prime_equal=req["sha"]==r["prime_hash"]))
save("warm_boundary_trials.csv",trials)
if trials:
    d=defaultdict(dict);out=[]
    candidates=defaultdict(list)
    for r in trials:
        if r["run"].startswith("alignment-counted-"):candidates[r["run"]].append(r)
    seeded={v[0]["rep"]:key for key,v in sorted(candidates.items()) if len(v)==27 and all(r["load_bytes"] is not None for r in v)}
    for r in trials:
        if r["mode"]=="native" and r["rep"] in seeded and r["run"]!=seeded[r["rep"]]:continue
        if r["run"].startswith("alignment-counted-") and r["rep"] not in seeded:continue
        if not r["observe"]:d[r["length"],r["rep"],r["trial"]][r["mode"]]=r
    report=[]
    for length in sorted({k[0] for k in d}):
        procs=defaultdict(list);bs=[];matched=0
        for (n,rep,trial),v in d.items():
            if n!=length or set(v)!={"native","resident"}:continue
            a,b=v["native"],v["resident"]
            if a["output"]!=b["output"]:continue
            matched+=1
            if a["load_bytes"] is not None:bs.append(a["load_bytes"])
            procs[rep].append(a["ttft_ms"]-b["ttft_ms"])
        values=[median(x) for x in procs.values()]
        if not values:continue
        half=4.30265273*stdev(values)/(3**.5) if len(values)==3 else None
        est=mean(values)
        out.append(dict(length=length,process_pairs=len(values),matched_trials=matched,positive_loads=sum(x>0 for x in bs),bytes_observed=len(bs),
                        median_load_MiB=median(bs)/2**20 if bs else None,mean_delta_ms=est,ci95lo=est-half if half is not None else None,ci95hi=est+half if half is not None else None))
        report.append([length,matched,f"{sum(x>0 for x in bs)}/{len(bs)}",fmt(median(bs)/2**20 if bs else None),fmt(est),
                       f"[{fmt(est-half)}, {fmt(est+half)}]" if half is not None else "—"])
    save("warm_boundary_summary.csv",out)
    if seeded:s+="\n首次扫描中，部分进程在第一次加载之前尚未导出该计数器。下表采用单独重复的原生服务：先以无关提示强制完成一次加载并确认计数器已出现，再清空缓存和预热每个目标提示。驻留对照及初次原生扫描均保留。\n"
    s+="### 相邻长度与连接器对照\n\n单请求先在同一服务预热，再原样重复三次。每一组只在预热之前清空缓存。原生 CPU 卸载和 GPU-only 分别独立启动三个进程，按相同长度、重复编号与输出逐一匹配。正差值表示原生连接器 TTFT 更长。\n\n"+tab(["实收 token","输出相同的配对","发生 H2D/有计数","每次中位 MiB","原生减 GPU-only TTFT ms","进程均值差的近似 95% 区间"],report)+"\n\nGPU-only 路径仍然需要计算最后 token。该对照定量比较两种完整服务路径；直接跳过末页 H2D 的实现及其在并行 LATS 中的净收益尚未测量。[独立进程估计](tables/warm_boundary_summary.csv) · [原始波次归一表](tables/warm_boundary_trials.csv)\n"
doc=root/"REPORT.md";marker="<!-- page-boundary -->"
doc.write_text(doc.read_text(encoding="utf8").split(marker)[0].rstrip()+"\n\n"+marker+"\n\n"+s.rstrip()+"\n",encoding="utf8")
