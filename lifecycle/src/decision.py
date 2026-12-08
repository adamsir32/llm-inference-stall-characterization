"""Write the project decision from verified exposure, physical controls and coverage."""
import csv
import gzip
import json
from pathlib import Path
from statistics import median
root=Path(__file__).resolve().parents[1];tables=root/"tables"
def read(name):
    p=tables/name
    if not p.exists():return []
    with (gzip.open if p.suffix==".gz" else open)(p,"rt",encoding="utf8") as f:return list(csv.DictReader(f))
def total(v,k):return sum(float(r[k]) for r in v if r.get(k))
ex=read("agent_wave_exposure.csv");alljobs=read("agent_restore_jobs.csv")
jobs=[r for r in alljobs if r["temporal_return"]=="True"]
def fraction(x,den):return f"{100*x/den:.4f}%" if den else "—"
if not ex:raise SystemExit("Need observed real waves")
den=total(ex,"total_session_ms")
known=int(total(ex,"observed"));hits=int(total(ex,"returns_loaded"))
prep=total(jobs,"prep_thread_ms");sub=total(jobs,"submit_thread_ms")
worker=total(jobs,"worker_to_scheduler_ms")
wait=total(ex,"union_async_wait_ms")
stages=[float(r["gpu_event_ms"]) for r in jobs if r.get("gpu_event_ms")]
native=[r for r in read("paired.csv.gz") if r["run"].startswith("native-") and "obs0/" in r["run"]]
good=[r for r in native if r["exact_restore"]=="True" and r["peer_output_match"]=="True" and r["donor_output_match"]=="True"]
late=[r for r in good if float(r["peer_last_ms"])>0];late_pct=f"{len(late)}/{len(good)}"
qp=read("agent_fragment_sizes.csv")
hist=read("historical_job_summary.csv")
selected=next(r for r in hist if r["policy"]=="native" and float(r["size_MiB"])==1024)
operator=read("operator_interference.csv")
worst=lambda mode:max((r for r in operator if r["mode"]==mode and r["metric"]=="op_slowdown_pct"),key=lambda r:float(r["median"]))
ops=""
if operator:
    dma,sm=worst("h2d"),worst("h2d_sm114")
    ops=f"算子级连续 H2D 最大发生在 {dma['op']}（+{float(dma['median']):.1f}%），114 CTA 的 SM 搬运最大值发生在 {sm['op']}（+{float(sm['median']):.1f}%）。"
f="## AgentDMA 立项判断与归因边界\n\n"
f+=f"**优先验证恢复完成通知和准入；当前证据不足以支持专用 DMA 命令生产硬件。** 将所有带来源观测的自然和限容工况相加，{known} 个工具返回候选中 {hits} 个实际触发加载。各工况权重由本次扫描决定，部署预测应使用上文逐条件的发生率。关联到工具返回的 CPU 填表线程时间总计 {prep:.3f} ms，提交线程时间 {sub:.3f} ms，合计占同一批会话累计时长的 {fraction(prep+sub,den)}。即便这些工作全部消失，只有暴露在关键路径的部分才能回收到 TCT。该口径不包含写回、后台负载变化或跨请求反馈。\n\n"
f+=f"对应加载的 worker 通知至 scheduler 接收累计 {worker:.2f} ms，占会话时间 {fraction(worker,den)}。所有真实会话的异步恢复至准入等待取会话内并集后共 {wait:.2f} ms，占 {fraction(wait,den)}。这些是固定轨迹下消除整段等待的宽松上界。Phase 2 的同轮预算已在 1 GiB、8 路 decode 条件下把末次 H2D 到首次消费从 31.15 ms 压到 0.46 ms。恢复方平均提前 41.09 ms 得到首 token，最后一个在线请求平均晚 21.79 ms 结束。新一轮无插桩、输出和字节数都匹配的驻留对照中，{late_pct} 个波次出现最后一个在线请求延迟。\n\n"
f+=f"| 归因候选 | 已观察到的量 | 仍可归因的范围以及研究价值 |\n|---|---|---|\n"
f+=f"| 主机生成或提交 | 真实返回加载合计 {prep+sub:.3f} ms 线程时间。软件片段分布与门控提交、预排设备执行和批量 API 有同粒度对照。 | 以会话时长计的固定轨迹上限为 {fraction(prep+sub,den)}。通用命令生产硬件优先级低。 |\n"
f+="| 模型 kernel 迟发 | 共享服务有物理批次和 worker execute 记录。重型 CUPTI 另有关联驱动调用、设备执行和首个消费批次。 | 没有消除单一 CPU 生产阶段而保持其余依赖不变的反事实。只能给出对应提交到设备区间，独立损失比例未知。 |\n"
f+="| 关键 metadata 等待 | 历史同量纯拷贝改为模型主体提交后发射，4 GiB 的整波增量由 5.06 ms 变为 4.71 ms。 | 这 0.35 ms 是整条放置策略的差值，不能独占归因到 metadata。本版 MRV2 的未合并改动没有作为基线。 |\n"
f+=f"| Copy Engine 排队或流依赖 | 历史 1 GiB 异步轨迹驱动调用返回到 H2D 开始 {float(selected['signed_api_end_to_start_ms']):.2f} ms。同轮预算约 0.008 ms。 | 可研究调度顺序和短请求公平性。该区间包含设备依赖，硬件队列单独占比未知。 |\n"
f+=f"| SM 搬运抢占算子资源 | {ops} | 可选择拷贝后端和计算窗口。还需端到端对照支持真实工作流受益，单算子减速无法直接换算为整机损失。 |\n"
f+="| DMA 共享访存与 PCIe | 真实 1 GiB H2D 与计算重叠 97.4%，复制有效带宽 52.33 GB/s。纯拷贝 1 GiB 控制的整波增量为 1.60 ms，设备 Event 为 18.71 ms。 | 搬运和模型双方都应计价，L2、HBM、链路贡献无法通过一个 slowdown 唯一分解。 |\n"
f+=f"| 完成通知和计算准入 | 同一真实请求 ID 上，通知至接收合计 {worker:.2f} ms。预算干预及其对同批请求的代价可复核。 | 建议立项为恢复准入与在线请求代价研究，固定轨迹上限和已有机制收益见上。 |\n"
f+="| 批次组成变化 | 有驻留加入、恢复加入、只 decode、只拷贝及真实物理 prefill/decode 分类记录。 | 报告逐请求、整波和吞吐差值。不同步到达导致不同批次，单一新增计算的独立比例无充分证据。 |\n\n"
f+="优先级依据包括事件频率、每次可干预的时间和受影响的其他请求。负收益和不同 token 输出的配对保留在原表中。分支、时间重叠和正常批次边界使各行的百分比不具有可加性。[逐阶段链条](tables/restore_stages.csv.gz) · [条件分母](tables/agent_wave_exposure.csv) · [全部恢复对照](tables/paired.csv.gz) · [逐请求尾部代价](tables/controlled_request_effects.csv.gz)\n"
if (tables/"warm_boundary_trials.csv").exists() or any((root/"raw").glob("alignment-*/*/done.json")):
    f+="\n另一个可独立立项的软件问题是本地与外部缓存对提示末页的命中规则。长上下文 LATS 中这一类恢复出现在分支重复请求上，工具返回计数会漏掉。相邻长度、GPU-only、具备真实模型输出的原生连接器对照及其时间上限见下一节。\n"
doc=root/"REPORT.md";src=doc.read_text(encoding="utf8");marker="<!-- project-decision -->";src=src.split(marker)[0].rstrip()
doc.write_text(src+"\n\n"+marker+"\n\n"+f,encoding="utf8")
