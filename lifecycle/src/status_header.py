"""Refresh the report's opening from the same published snapshot used for all tables."""
import csv,gzip,json
from collections import Counter
from datetime import datetime,timezone,timedelta
from pathlib import Path
root=Path(__file__).resolve().parents[1];tables=root/"tables";raw=root/"raw"
def read(name):
    p=tables/name
    if not p.exists():return []
    with (gzip.open if p.suffix==".gz" else open)(p,"rt",encoding="utf8") as f:return list(csv.DictReader(f))
sessions=read("live_sessions.csv.gz");requests=read("live_requests.csv.gz");jobs=read("agent_restore_jobs.csv")
v=read("agent_wave_exposure.csv");done={p.parent.parent.name for p in raw.glob("*/*/done.json")}
gate=[json.loads(l) for l in (raw/"gpu_gate.jsonl").read_text().splitlines() if l.strip()]
last=gate[-1] if gate else None
stamp=datetime.fromtimestamp(last["unix"],timezone(timedelta(hours=8))).strftime("%m-%d %H:%M") if last else "—"
audit=json.loads((tables/"audit.json").read_text())
paired=read("paired.csv.gz");matched=sum(x["exact_restore"]=="True" and x["donor_output_match"]=="True" and x["peer_output_match"]=="True" for x in paired)
rt=[j for j in jobs if j["temporal_return"]=="True"]
def median_phase(key):
    from statistics import median
    values=[float(r[key]) for r in rt if r.get(key)]
    return f"{median(values):.3f}" if values else "未知"
labels=sorted(set(j["setting"] for j in v),key=lambda r:int(r.split("-")[1][:-1]))
stats=[]
for label in labels:
    group=[r for r in v if r["setting"]==label]
    n=sum(int(x["observed"]) for x in group);k=sum(int(x["returns_loaded"]) for x in group)
    stats.append(f"{label.split('-')[1].replace('G',' GiB')} 为 {k}/{n}")
summary="，".join(stats)
boundary=read("reference_boundary.csv")
extra=""
if boundary:
    extra=f"长上下文参考材料揭示了另一类流量：LATS 分支产生 {sum(int(x['lats_loaded']) for x in boundary)} 次加载，相关工具返回加载为 {sum(int(x['returns_loaded']) for x in boundary)} 次。按请求 ID、页大小和相邻提示长度追查，集中在已经高度复用的提示末页。[长上下文分组](tables/reference_boundary.csv)"
workflow_counts=Counter(s["agent"] for s in sessions)
head=f"""# 单张 H100 上多 Agent 的 KV 生命周期与搬运干扰

每个并发波次中的 ReAct、LATS 和 Mini-SWE-Agent 共享一个 Llama-3.1-8B BF16 服务。独立重复重新启动服务。已归档 **{len(sessions)} 个真实会话、{len(requests):,} 次模型请求、{len(done)} 个完成的服务或微基准条件**。工具返回后的候选请求通过请求 ID 关联到引擎 KV 查询和实际加载 job。按 GPU KV 池容量，实际恢复数/可追踪候选数分别为 **{summary}**。容量限制、受控工具等待和显式清缓存的对照各自保留分母。

{len(rt)} 个关联到工具返回的加载共搬回 {sum(int(j["bytes"]) for j in rt)/2**20:,.1f} MiB。单独的受控服务比较了 {len(paired)} 对恢复与驻留波次，{matched} 对同时满足字节与全体输出一致。DMA 微基准通过全量校验的试验为 {audit.get("dma_verified_trials",0):,} 次，目前有 {len([n for n in done if n.startswith("dma-r")])} 个独立进程；算子与其对照通过 {audit.get("operator_verified_trials",0):,} 次校验。真实返回的命令生成、物理执行与完成通知时间分别计量。[逐请求恢复](tables/agent_restore_jobs.csv) · [各工况分母](tables/agent_wave_exposure.csv) · [完整阶段链](tables/restore_stages.csv.gz) · [复现说明](REPRODUCE.md)

**AgentDMA 的研究优先级首先是恢复通知与准入。** 对上述工具返回加载，填表、后端提交、设备 Event 和 worker 通知至 scheduler 接收的中位数分别为 {median_phase("prep_ms")}、{median_phase("submit_ms")}、{median_phase("gpu_event_ms")} 和 {median_phase("worker_to_scheduler_ms")} ms。专用命令生产硬件的立项依据较弱；软件预算已有实测收益，同时会改变在线请求的完成时间。各类固定轨迹收益上界和双方代价见文末。

{extra}

数据截止点取自最新发布的实验快照。当前快照最近一条共享卡门禁记录为北京时间 {stamp}。每个条件仅纳入已写入完成标记的尝试，失败和截断的服务记录保存在服务器。"""
doc=root/"REPORT.md";old=doc.read_text(encoding="utf8");boundary="## 工具返回有多少次可能影响推理"
if boundary not in old:raise ValueError("historical boundary")
doc.write_text(head+"\n\n"+boundary+old.split(boundary,1)[1],encoding="utf8")
