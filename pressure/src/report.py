"""Build the Chinese Markdown and self-contained HTML from the same analyzed tables."""
import base64
from datetime import datetime, timedelta, timezone
import html
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
import mistune

root=Path(__file__).resolve().parents[1];t=root/"tables"
def read(name):return pd.read_csv(t/name,low_memory=False) if (t/name).exists() else pd.DataFrame()
def fmt(v):
    if pd.isna(v):return "—"
    if isinstance(v,(bool,np.bool_)):return "是" if v else "否"
    if isinstance(v,(int,float,np.number)):
        return f"{v:,.3f}".rstrip("0").rstrip(".") if float(v)!=int(v) else f"{int(v):,}"
    return str(v).replace("|","／")
def md(df,columns):
    if df.empty:return "此快照中没有通过该筛选的工况。"
    return "\n".join(["| "+" | ".join(columns.values())+" |","| "+" | ".join(["---"]*len(columns))+" |"]+["| "+" | ".join(fmt(r[k]) for k in columns)+" |" for _,r in df.iterrows()])
def fig(name,caption):return f"![{caption}](figures/{name}.png)" if (root/"figures"/(name+".png")).exists() else ""
def link(name,title):return f"[{title}](tables/{name})"
def ns(v):return fmt(v)
w=read("waves.csv");r=read("requests.csv.gz");jobs=read("transfers.csv.gz");ci=read("process_intervals.csv");arb=read("arb.csv.gz");pareto=read("pareto.csv")
join=read("join_pairs.csv");fg=read("foreground.csv.gz");lay=read("layers.csv");ora=read("oracles.csv");cache=read("oracle_cache.csv");agents=read("agent_pairs.csv")
critical=read("critical_output.csv.gz");duplex=read("cupti_overlap.csv");hw_ranges=read("nsys_ranges.csv")
output_pairs=read("output_interactions.csv");output_intervals=read("output_intervals.csv")
ready_verdict=""
if len(output_intervals):
    ready_ci=output_intervals[output_intervals.metric.eq("ready")].set_index("contrast")
    if "native_delta" in ready_ci.index and ready_ci.at["native_delta","process_pairs"]>=3:
        x=ready_ci.loc["native_delta"];interaction=ready_ci.loc["interaction"]
        same=output_pairs[output_pairs.matched]
        payloads=same.native_write_bytes.unique()
        size=f"每个写回窗口实测 {fmt(payloads[0]/2**30)} GiB。" if len(payloads)==1 else ""
        ready_verdict=(f"默认输出流在 {int(x.process_pairs)} 个独立种子中，开启后台 D2H 后，从主流就绪标记至 "
            f"64 B token 回传后的 p95 平均增加 {fmt(x.mean_us)} µs，进程间 95% t 区间为 "
            f"[{fmt(x.low_us)}, {fmt(x.high_us)}] µs。{size}高优先级相对默认流的写回效应差为 "
            f"{fmt(interaction.mean_us)} µs，区间为 [{fmt(interaction.low_us)}, {fmt(interaction.high_us)}] µs。"
            "这一窗口在主流已记录生产进度后计时，无法解释生产者完成前的等待或高负载 Agent 的整次响应。")
write_overlap=pd.DataFrame();ready_stats=pd.DataFrame();write_observation=""
if len(critical):
    token=critical[critical.field.eq("sampled_token_ids") & critical.writeback_match].copy()
    token["exposed"]=token.writeback_during_wait_us.gt(0)
    grouping=["mode","host_tools","direction"]
    per=token.groupby(grouping+["run"],as_index=False).agg(count=("bytes","size"),exposed=("exposed","sum"),
        write_p95=("writeback_during_wait_us",lambda a:a.quantile(.95)),write=("writeback_during_wait_us","sum"),
        kernel_write=("writeback_with_kernel_during_wait_us","sum"))
    per["kernel_share"]=100*per.kernel_write/per.write.where(per.write.gt(0))
    write_overlap=per.groupby(grouping,as_index=False).agg(processes=("run","size"),count=("count","sum"),
        exposed=("exposed","sum"),low=("write_p95","min"),high=("write_p95","max"),
        kernel_low=("kernel_share","min"),kernel_high=("kernel_share","max"))
    write_only=per[per["mode"].eq("hostprofile") & per.host_tools.eq(1) & per.direction.eq("d2h")]
    if len(write_only) and write_only.kernel_share.notna().all():
        write_observation=(f"仅注入后台 D2H 并同时执行 CPU 工具时，{len(write_only)} 个诊断进程中 "
                           f"{int(write_only.exposed.sum())}/{int(write_only['count'].sum())} 次 token 回传在 API 返回后、"
                           f"设备开始拷贝前经历了后台写回。各进程的写回重叠时长中，{fmt(write_only.kernel_share.min())}%"
                           f" 至 {fmt(write_only.kernel_share.max())}% 同时有 GPU kernel 执行。")
    marks=token.dropna(subset=["main_to_after_us"])
    ready_stats=marks.groupby(grouping+["rep"],as_index=False).agg(count=("bytes","size"),
        main=("main_to_before_us",lambda a:a.quantile(.95)),copy=("before_to_after_us",lambda a:a.quantile(.95)),
        total=("main_to_after_us",lambda a:a.quantile(.95)),device=("device_us",lambda a:a.quantile(.95)))
host=read("host_process.csv");host_dma=read("host_dma_pairs.csv")
triple=read("host_cupti.csv.gz")
chains=read("controlled_cupti.csv");factorial=read("factorial.csv");revisits=read("revisits.csv.gz")
interactions=read("join_dma_intervals.csv")
device_control=read("counterfactual_device_windows.csv")
if len(device_control):
    device_control["marked_overlap_pct"]=100*device_control.marked_copy_kernel_ms/device_control.marked_copy_ms.where(device_control.marked_copy_ms.gt(0))
stages=read("controlled_stages.csv.gz")
routes=read("controlled_routes.csv")
forward_pairs=read("physical_forward_pairs.csv")
fixed_pairs=read("fixed_batch_pairs.csv")
shortcuts=read("notification_pairs.csv")
separations=read("split_ready_steps.csv")
ordering=read("restore_order.csv.gz");entry_sizes=read("restore_fragments.csv")
reuse=read("reuse_lifetime.csv.gz")
burst_windows=read("natural_cupti_windows.csv");burst_devices=read("natural_cupti_jobs.csv.gz")
burst_attempts=read("natural_cupti_attempts.csv")
issuer=read("issuer_intervals.csv")
read_policies=w[w["mode"].isin(["readnative","readnativerepair","read420","ttlhigh"])].copy()
read_policies["relay_setting"]=[json.loads((root/"raw/unpacked"/run/"config.json").read_text()).get("process_options",{}).get("relay_keepalive_seconds","aiohttp 默认") for run in read_policies.run]
issuer_example=""
if len(issuer):
    coarse=issuer[issuer.frag.eq(2**21)].set_index("dir")
    if {0,2}<=set(coarse.index):
        same,reverse=coarse.loc[0],coarse.loc[2]
        issuer_example=(f"在最大 2 MiB 条目、256 MiB 在途预算下，长短均为 H2D 时，独立线程把发起时刻提前 {fmt(-same.dispatch_delta_us)} µs，"
                        f"从预定到达到短搬运完成的均值差为 {fmt(same.finish_delta_us)} µs（95% 区间 {fmt(same.finish_ci_low_us)} 至 {fmt(same.finish_ci_high_us)}）。"
                        f"保持长搬运为 H2D、将短搬运改为 D2H，完成时间差为 {fmt(reverse.finish_delta_us)} µs（{fmt(reverse.finish_ci_low_us)} 至 {fmt(reverse.finish_ci_high_us)}）。"
                        "这些差值来自独立传输对照。真实 Agent 的收益还取决于同类长短搬运同时出现的频率。")
restore_cpu=read("native_restore_cpu.csv")
backend=read("backend_dependency.csv")
backend_deltas=read("backend_contrasts.csv")
backend_interpretation=""
if len(backend):
    query_counts=backend.groupby(["fragment","access_order","dependency"]).gate_complete_at_query.agg(["sum","size"])
    per_process=backend.groupby(["fragment","access_order","dependency","rep"],as_index=False)[["thread_ms","wall_ms","gate_ms","copy_after_ms"]].median()
    backend=per_process.groupby(["fragment","access_order","dependency"],as_index=False).agg(
        n=("rep","nunique"),cpu_ms=("thread_ms","median"),wall_ms=("wall_ms","median"),gate_ms=("gate_ms","median"),finish_ms=("copy_after_ms","median"))
    backend=backend.join((query_counts["sum"].astype(str)+"/"+query_counts["size"].astype(str)).rename("gate_counts"),on=["fragment","access_order","dependency"])
if len(backend_deltas):
    native_deltas=backend_deltas[backend_deltas.access_order.eq("ANY")].set_index("condition")
    interaction=native_deltas.loc["dependent_minus_independent"]
    if interaction.processes>=3:
        backend_interpretation=(
            f"在原生 H2D 所用的 ANY 条件下，保持辅助 kernel 相同，仅增加拷贝流对它的事件依赖，"
            f"64 KiB 相比 2 MiB 条目的额外后端线程时间又增加 {fmt(interaction.thread_ms)} ms"
            f"（进程配对交互项，95% t 区间 {fmt(interaction.thread_ms_low)} 至 {fmt(interaction.thread_ms_high)} ms）。"
            f"对应的设备完成时间交互项为 {fmt(interaction.copy_after_ms)} ms"
            f"（{fmt(interaction.copy_after_ms_low)} 至 {fmt(interaction.copy_after_ms_high)} ms）。"
            "线程计时与设备事件描述不同代价。该对照使用预建的地址数组，线上是否具备连续的物理布局、相同的流依赖，以及节省的 CPU 时间是否处在任务关键路径上，需要分别核对。")
frontier=read("policy_frontier.csv")
protocols=read("protocol_pairs.csv")
layouts=read("layout_runtime.csv")
modules=read("runtime_modules.csv");slices=read("software_slices.csv.gz")
pending=read("software_pending_waits.csv")
pending_note=""
if len(pending):
    pending["host_wait_pct"]=100*pending.short_host_wait_ms/pending.tool_to_short_token_ms
    witnessed=pending[pending.verified & pending.other_live_loads.eq(0) & pending.all_long_submitted_first.eq(True)]
    pending_counts=(f"全部 {len(pending)} 次受控双作业观测中，{int(pending.verified.sum())} 次通过完整作业与字节核验，"
                    f"{len(witnessed)} 次只有这两个作业可见且长作业的最后提交早于短作业首次提交。")
    focus=witnessed[witnessed["mode"].isin(["pr70741default","pr70741mid"]) & witnessed.B.isin([8,16]) & witnessed.rep.eq(3)]
    for b,arms in focus.groupby("B"):
        settings=arms.set_index("mode")
        if len(arms)!=2 or set(settings.index)!={"pr70741default","pr70741mid"}:continue
        default,mid=settings.loc["pr70741default"],settings.loc["pr70741mid"]
        pending_note+=(f"{int(b)} 路前台下，短作业在 worker 返回成功后到首次调用搬运后端之间等待 "
                       f"{fmt(default.short_host_wait_ms)} ms（默认）和 {fmt(mid.short_host_wait_ms)} ms（中等限额）。"
                       f"这两个等待窗内，worker 分别又完整提交了长作业的 {int(default.long_slices_in_wait)} 和 {int(mid.long_slices_in_wait)} 段。")
preset=read("preset_intervals.csv")
preset_detail=read("preset_pairs.csv")
preset_diagnostics=pd.DataFrame()
wait_summary=pd.DataFrame()
replicated_wait=""
if "wait_processes" in preset:
    wait_summary=preset[preset["mode"].eq("pr70741mid") & preset.reference.eq("pr70741default")
                        & preset.observer.eq(1) & preset.wait_processes.notna()].copy()
    wait_summary["condition"]=wait_summary.cohort.map({"verified_host_wait":"等长且 H2D 相同",
        "fixed_length":"另要求 D2H 相同","identical_tokens":"另要求全部输出相同"})
if len(preset_detail) and len(pending):
    obs=preset_detail[preset_detail.observer.eq(1) & preset_detail["mode"].eq("pr70741mid")
                      & preset_detail.reference.eq("pr70741default")]
    waits=pending.loc[pending.verified,["run","B","short_host_wait_ms"]]
    preset_diagnostics=obs.merge(waits,on=["run","B"],validate="one_to_one").merge(
        waits.rename(columns={"run":"ref_run","short_host_wait_ms":"default_wait"}),on=["ref_run","B"],validate="one_to_one")
    preset_diagnostics["extra_store_mib"]=(preset_diagnostics.store_bytes-preset_diagnostics.ref_store_bytes)/2**20
    for summary in wait_summary.itertuples():
        if summary.cohort!="fixed_length" or summary.wait_confirmations!=2 or summary.wait_processes<3:continue
        checks=preset_diagnostics[preset_diagnostics.B.eq(summary.B)&preset_diagnostics.fixed_length_audited]
        replicated_wait+=(f"{int(summary.B)} 路前台的 {int(summary.wait_processes)} 个独立观测进程对中，缩小提交和在途限额后，"
            f"短作业首次提交前的等待有 {int(summary.wait_increases)} 次增加，平均增加 {fmt(summary.delta_host_wait_ms)} ms"
            f"（描述性 95% t 区间 {fmt(summary.host_wait_low)} 至 {fmt(summary.host_wait_high)} ms）。"
            f"各对的 H2D、D2H 字节和生成长度相同。长短恢复方共有 {int(checks.differing_donors.sum())} 个输出序列改变，"
            f"前台共有 {int(checks.differing_slots.sum()-checks.differing_donors.sum())} 个序列改变。")
preset_note=""
if len(preset_detail):
    mid=preset_detail[preset_detail.fixed_length_audited & preset_detail.observer.eq(0) &
                      preset_detail["mode"].eq("pr70741mid") & preset_detail.reference.eq("pr70741default")]
    if len(mid):
        preset_note=(f"在已通过配对的 {len(mid)} 次中，短恢复从工具返回到首 token 的时间有 "
                     f"{int(mid.delta_short_ms.gt(0).sum())} 次增加。{2*len(mid)} 个恢复请求中有 "
                     f"{int(mid.differing_donors.sum())} 个生成序列发生变化，"
                     f"{int(mid.slots.sum()-2*len(mid))} 个前台请求中有 "
                     f"{int(mid.differing_slots.sum()-mid.differing_donors.sum())} 个序列发生变化。")
calibration_file=root/"raw/calibrations.json"
calibration=pd.DataFrame(json.loads(calibration_file.read_text())) if calibration_file.exists() else pd.DataFrame()
decisions=read("oracle_decisions.csv.gz")
prefix=read("oracle_prefix_replay.csv.gz")
tail=read("tail_boundary.csv.gz")
tail_counts=pd.DataFrame()
tail_pairs=protocols[protocols["mode"].eq("taillocal") & protocols.ref_mode.eq("cascadebase") & protocols.protocol_pass].copy() if len(protocols) else pd.DataFrame()
tail_evidence=""
if len(tail_pairs):
    observed=tail_pairs[tail_pairs.observer.eq(1)]
    default=tail[tail.run.isin(observed.ref_run) & tail.local_policy.eq(False)] if len(tail) else tail
    local=tail[tail.run.isin(observed.run) & tail.local_policy.eq(True)] if len(tail) else tail
    if len(local) and len(default):
        jobs=int(default.verified_page.sum())
        tail_evidence=(f"对照和干预协议均验证的 {len(observed)} 个观测种子中，默认策略有 {jobs}/{len(default)} 次末页查询"
                       f"对应恰好一个已完成的 2 MiB H2D，共 {2*jobs:,} MiB。开启末页重算后，"
                       f"{len(local):,} 次命中干预规则的查询共对应 {int(local.job_count.sum())} 个 H2D 作业。"
                       "这些计数包含响应未走到最终用量的查询。各组闭环运行独立，候选请求数量可以不同。")
    tail_pairs["delta_load"]=tail_pairs.load_GiB-tail_pairs.ref_load_GiB
    tail_pairs["delta_tct_s"]=tail_pairs.tct_delta_ms/1000
if len(tail):
    last_page=tail[tail.session.str.startswith("lats-") & tail.final_usage.eq(1) & tail.N.eq(tail.prompt) &
                   tail["mode"].isin(["native","cascadebase","taillocal"]) & tail.cpu.gt(0)].copy()
    last_page["policy_checked"]=last_page.local_policy.notna()
    tail_counts=last_page.groupby(["mode","gpu","cpu","prompt"],as_index=False).agg(
        processes=("run","nunique"),eligible=("rid","size"),external=("external",lambda a:a.eq(16).sum()),
        loaded=("verified_page","sum"),checked=("policy_checked","sum"))
prefix_table=pd.DataFrame();prefix_observation=""
if len(prefix):
    examples=prefix[prefix["mode"].isin(["native","readnativerepair"]) & prefix.N.eq(16384) &
                    prefix.publication.isin(["arrival","response_end"])].copy()
    examples["gpu_gib"]=examples.gpu_pages/512
    examples["cpu_gib"]=examples.cpu_pages/512
    prefix_table=examples.groupby(["mode","B","gpu_gib","cpu_gib","publication","lookup_clock"],as_index=False).agg(
        runs=("run","nunique"),requests=("rid","size"),publishers=("publisher","sum"),
        pages=("prompt_pages","sum"),unlimited=("unlimited_prefix","sum"),combined=("combined_prefix","sum"),
        anywhere=("combined_anywhere","sum"),cpu=("cpu_pages_in_prefix","sum"))
    prefix_table["stranded"]=prefix_table.anywhere-prefix_table.combined
    prefix_table["publication"]=prefix_table.publication.map({"arrival":"引擎到达","response_end":"响应结束"})
    prefix_table["lookup_clock"]=prefix_table.lookup_clock.map({"engine_arrival":"引擎到达","first_gpu_query_end":"首次 GPU 查询结束"})
    ends=prefix[prefix.publication.eq("response_end")].pivot(index=["run","rid"],columns="lookup_clock",values="unlimited_prefix")
    if "first_gpu_query_end" in ends:
        paired=ends.dropna()
        later=paired.first_gpu_query_end-paired.engine_arrival
        prefix_observation=(f"同一请求具备两个取样时刻的共有 {len(paired):,} 个。即使允许无限保留，在 "
                            f"{int(later.gt(0).sum()):,} 个请求中，把查询移至实际 GPU 查询结束时仍能取得更长的前缀，"
                            f"累计多出 {int(later.sum()):,} 页次。这部分差异来自两次取样之间结束的其他请求。")
cost_summary="";cost_sizes=pd.DataFrame()
if len(decisions):
    positive=decisions[decisions.cpu_only_pages.gt(0)]
    cost_summary=f"按理想替换模型回放这批轨迹时，有 {len(positive):,} 次请求存在仅在 CPU 命中的页，其中 {positive.modeled_recompute_ms.notna().sum():,} 次具有同布局、长度在量程内的重算估计。"
    priced=positive.dropna(subset=["modeled_recompute_ms"])
    if len(priced):
        priced=priced.copy()
        priced["payload"]=pd.cut(priced.cpu_only_pages.mul(2),[0,2,16,128,512,float("inf")],
            labels=["2","(2,16]","(16,128]","(128,512]",">512"])
        cost_sizes=priced.groupby("payload",as_index=False,observed=True).agg(
            n=("rid","size"),runs=("run","nunique"),dma=("ideal_dma_ms","median"),
            compute=("modeled_recompute_ms","median"),extra=("extra_load_ms_to_tie","median"),
            low=("extra_load_ms_to_tie",lambda a:a.quantile(.05)),high=("extra_load_ms_to_tie",lambda a:a.quantile(.95)))
        cheaper=priced.ideal_dma_ms.lt(priced.modeled_recompute_ms)
        recompute=priced.ideal_dma_ms.gt(priced.modeled_recompute_ms)
        cost_summary+=(f"在这 {len(priced):,} 次中，按隔离带宽加载的预测时间有 {int(cheaper.sum()):,} 次短于重算，"
                       f"重算较短为 {int(recompute.sum()):,} 次，相同为 {int((~(cheaper|recompute)).sum()):,} 次。"
                       f"逐请求的理想加载与孤立重算成本中位数分别为 {fmt(priced.ideal_dma_ms.median())} 和 "
                       f"{fmt(priced.modeled_recompute_ms.median())} ms。实际 PCIe 排队、并发算力竞争和共享前缀长度均会改变选择。")
        enough=priced[priced.cost_seed_count.ge(3)]
        if len(enough):
            cost_summary+=(f"将每个种子的重算曲线单独插值，{int(enough.dma_faster_seeds.eq(enough.cost_seed_count).sum()):,}/"
                           f"{len(enough):,} 次请求在所有可用种子下均为加载预测较快。")
        bounded=priced[priced.observed_load_jobs.gt(0) & priced.jobs_with_admission.eq(priced.observed_load_jobs)]
        if len(bounded):
            cost_summary+=(f"其中 {len(bounded):,} 次也存在实测 H2D 且每笔均有准入时间。实测提交至准入在本请求内的区间并集中位数为 "
                           f"{fmt(bounded.own_observed_wait_ms.median())} ms。假设理想服务成本全部占用同一串行窗口，截零差额中位数为 "
                           f"{fmt(bounded.direct_wait_opportunity_ms.median())} ms，仅描述该交集里的请求。")
catalog=json.loads((root/"raw/catalog.json").read_text());ports=json.loads((root/"raw/ports.json").read_text())
sections=[]
def section(title,*paras):sections.append("## "+title+"\n\n"+"\n\n".join(x for x in paras if x))
status_path=root/"raw/campaign-status.json"
coverage=json.loads(status_path.read_text()) if status_path.exists() else {}
complete=coverage.get("final",False)
intro=["# 高并发长上下文 Agent 的 KV 搬运、写回与恢复准入",
       ("本报告为本轮冻结交付。" if complete else "**阶段快照。后续测量仍在进行。**")+"单张 H100 PCIe 上共享一个 Llama-3.1-8B BF16 服务。波次按自身完成标记和起止计数验收，失败进程中已完整结束的波次单独保留。",
       f"本快照校验了 {len(catalog)} 个尝试归档。完整工作流波次共 {len(w)} 个，覆盖 {ns(w.sessions.sum())} 个会话、{ns(w.calls.sum())} 次可关联模型请求。受控恢复、DMA 和软件消融分别使用独立分母。[复现说明](REPRODUCE.md) · [归档索引](raw/catalog.json)"]
large=w[(w["mode"]=="native")&(w.gpu==48)&(w.cpu==24)&(w.B==64)&(w.N==16384)]
plain=large[large.observer==0].load_GiB.dropna()
if len(plain)>=3:
    obs_large=large[large.observer==1]
    intro.append(f"**在高负载下确实发生了大额恢复，触发来源决定了它的研究价值。** 扩充真实文档的 64×16K 工况中，{len(plain)} 个正常服务进程的整波 H2D 为 {fmt(plain.min())}–{fmt(plain.max())} GiB。可追踪的工具返回候选中，{fmt(obs_large.observed_candidates.sum())} 次有查询观测，{fmt(obs_large.restored_candidates.sum())} 次发生加载。成功任务吞吐、恢复方自身等待和其他会话延迟分别报告。")
if len(burst_devices):
    long_jobs=burst_devices[burst_devices.size_class.eq("long") & burst_devices.no_alternate_h2d_owner &
                           burst_devices.api_correlations.eq(1) & burst_devices.activities.eq(1)]
    timing=long_jobs.groupby("run").median(numeric_only=True)
    if len(timing)>=2:
        intro.append(f"**大额恢复的 CUDA API 与搬运有部分重叠。** 在 64×16K 的 {len(burst_attempts)} 个独立诊断进程中，{len(timing)} 个捕获到可唯一归属、仅有一条 API 和一条 H2D 活动的大额恢复，共 {len(long_jobs)} 次。API 内先于 H2D 的时段，进程内中位数为 {fmt(timing.api_before_first_ms.min())}–{fmt(timing.api_before_first_ms.max())} ms。API 与自身 H2D 重叠的中位数为 {fmt(timing.api_own_copy_overlap_ms.min())}–{fmt(timing.api_own_copy_overlap_ms.max())} ms。这组窗口支持进一步验证后端提交和依赖处理，还无法给出可消除时长。")
tails=arb[(arb.series=="tail")&(arb.long_bytes==2**30)&(arb.short_bytes==2**21)&arb.arrived_during] if len(arb) else arb
if len(tails):
    rates=tails.groupby("depth").bw.median()
    latency=tails.groupby(["rep","depth"]).short_latency_us.quantile(.95).groupby("depth").median()/1000
    if {0,1}<=set(rates.index):
        intro.append(f"**软件可显著缩短短搬运等待，也会降低长搬运带宽。** 固定 1 GiB 长 H2D 与 2 MiB 短 H2D，限制为一个在途批次时，短请求 p95 的跨进程中位从 {fmt(latency[0])} 降至 {fmt(latency[1])} ms，长传输带宽从 {fmt(rates[0])} 降至 {fmt(rates[1])} GB/s。此处的单位是一次受控传输，Agent 的端到端收益另由轨迹和匹配对照约束。")
cols={"B":"Agent 数","N":"参考材料目标 token","observer":"引擎观测","independent":"独立进程","calls":"模型请求","wall_s":"整波 s","load_GiB":"H2D GiB","store_GiB":"D2H GiB","tct_p95_ms":"进程内 TCT p95 的中位数 ms"}
base=ci[(ci["mode"]=="native")&(ci.gpu==48)&(ci.cpu==24)&(ci.N>=0)].sort_values(["B","N","observer"])
obs=read("observer_pairs.csv")
shapes=w[w.model_batches.notna()].groupby(["B","N"],as_index=False).agg(r=("run","nunique"),running=("engine_peak","max"),waiting=("queued_main_peak","max"),live=("model_live_peak","max"),padded=("model_padded_peak","max"),tokens=("model_tokens_peak","max"))
normal=w[(w["mode"]=="native")&(w.gpu==48)&(w.cpu==24)&(w.N>=0)&(w.observer==0)]
normal=normal.groupby(["B","N"],as_index=False).agg(n=("run","nunique"),passed=("passed","sum"),sessions=("sessions","sum"),ttft=("ttft_p95_ms","median"),itl=("itl_request_p95_median_ms","median"),itl_n=("itl_requests","sum"),throughput=("output_tok_s","median"),goodput=("goodput180","median"))
section("1　扩大并发后真实发生了多少搬运",md(base,cols),
    md(w[(w["mode"]=="native")&(w.gpu==48)&(w.cpu==24)&(w.N>=0)&(w.observer==0)].groupby(["B","N"],as_index=False).agg(calls=("calls","sum"),http200=("valid_calls","sum"),usage=("final_usage_calls","sum")),{"B":"并发","N":"目标 token","calls":"已关联尝试","http200":"收到 HTTP 200 响应头","usage":"记录最终 token 用量"}),
    "高并发时客户端可能提前断开。整波搬运与引擎计数包含这些尝试产生的工作；逐会话 TCT 配对要求两侧每次请求均有最终 token 用量，且全部输入与输出摘要逐次一致。任务通过率以工作流评分为准。",
    "N 为 0 表示历史工作流原始提示，其他非负目标是取自冻结语料的参考文档扩充。该实验改变每个独立会话看到的材料，输入和模型决定后续分支、工具及调用数。相同的名义并发乘积仍会形成不同的实际工作集。首个加载计数器惰性建立；缺少计数器时显示空值，具备完整引擎观察的无加载由逐请求 job 核实。",
    fig("traffic","左为整波两个方向的搬运量，右为等待请求引用的页与分配器新取出的页。"),link("process_intervals.csv","各工况进程间区间")+" · "+link("waves.csv","每次波次和指标分母"),
    ("观测扰动按同种模型、同任务编号、同并发和独立重启比较。闭环分支可能发生变化，配对表另列全部输入与输出摘要逐次相同的会话数。整波耗时差混合了插桩开销与轨迹差异。"+link("observer_pairs.csv","插桩与正常进程配对")) if len(obs) else "",
    "正常服务的流式性能和语义验收如下。TTFT 取波内请求 p95 再跨进程取中位，ITL 取请求内 p95 再按请求和进程逐级取中位。源客户端使用非流式响应时只进入任务完成时间和成功率。",
    md(normal,{"B":"并发","N":"目标 token","n":"进程","passed":"验收通过","sessions":"任务数","ttft":"TTFT p95 ms","itl":"请求 p95 ITL 中位 ms","itl_n":"有 ITL 的请求","throughput":"输出 token/s","goodput":"180 s SLO 成功任务/s"}),
    md(read_policies.sort_values(["observer","rep","mode"]),{"mode":"读取或保留策略","rep":"种子","observer":"引擎观测","relay_setting":"代理空闲复用秒数","calls":"尝试","final_usage_calls":"有最终用量","passed":"任务通过","wall_s":"整波 s","load_GiB":"H2D GiB","store_GiB":"D2H GiB","ttl_granted_pages":"TTL 累计保留页次","ttl_forced_reclaim_pages":"提前归还页次"}) if len(read_policies) else "",
    md(shapes,{"B":"客户端 Agent","N":"目标 token","r":"观测进程","running":"引擎运行峰值","waiting":"主等待队列峰值","live":"模型实际请求峰值","padded":"填充后请求峰值","tokens":"填充后 token 峰值"}) if len(shapes) else "早期波次记录调度器每步的有效请求数。Worker 的实际输入和 CUDA Graph 填充维度只在新增 InputBatch 观测中登记。")
if not r.empty:
    observed=r[(r.observer==1)&(r["mode"]=="native")&(r.gpu==48)&(r.cpu==24)&(r.N>=0)].copy()
    observed["returned"]=observed.candidate*observed.return_observed;observed["return_load"]=(observed.returned>0)&(observed.jobs>0)
    freq=observed.groupby(["B","N"]).agg(req=("rid","size"),candidates=("returned","sum"),loads=("return_load","sum"),all_jobs=("jobs","sum"),bytes=("loaded","sum")).reset_index()
    freq["GiB"]=freq.bytes/2**30
    identities=["run","B","N","gap","wait","session"]
    outcomes=read("sessions.csv.gz")[identities+["success"]]
    counted=observed.merge(outcomes,on=identities,validate="many_to_one")
    loads_by_delivery=counted[(counted.B==64)&(counted.N==16384)&(counted.jobs>0)].groupby(["final_usage","earlier_same_input"],as_index=False).agg(requests=("rid","size"),jobs=("jobs","sum"),gib=("loaded",lambda x:x.sum()/2**30))
    repeats=counted[(counted.B==64)&(counted.N==16384)&(counted.jobs>0)&(counted.earlier_same_input==1)].copy()
    repeats["previous_finished"]=repeats.prior_same_gap_ms>=0
    repeated=repeats.groupby(["prior_same_usage","previous_finished","final_usage"],as_index=False).agg(requests=("rid","size"),gib=("loaded",lambda x:x.sum()/2**30),gap_ms=("prior_same_gap_ms","median"),different=("prior_same_output",lambda x:(x==0).sum()))
    lifetime=reuse[(reuse.B==64)&(reuse.N==16384)&(reuse.gpu==48)&(reuse.cpu==24)&
                   (reuse.prior_same_usage==1)&(reuse.final_usage==1)&(reuse.prior_same_gap_ms>=0)].copy() if len(reuse) else reuse
    if len(lifetime):
        lifetime["late_GiB"]=lifetime.loaded.where(lifetime.arrival_to_first_query_ms>250,0)/2**30
        lifetime["slow_lookup"]=lifetime.arrival_to_first_query_ms>250
        clocks=lifetime.groupby(["mode","rep"],as_index=False).agg(n=("rid","size"),linked=("arrival_to_first_query_ms","count"),
            first_positive=("positive_on_first_query","sum"),relay=("prior_same_gap_ms","median"),lookup=("arrival_to_first_query_ms","median"),
            over=("slow_lookup","sum"),late_GiB=("late_GiB","sum"),release=("prior_release_ns","count"))
    else:clocks=lifetime
    counted["family"]=counted.session.str.split("-").str[0]
    counted["passed_session"]=counted.success==True
    counted["owner"]=counted["run"]+"/"+counted.session+"/"+counted.B.astype(str)+"/"+counted.N.astype(str)
    attributable=counted.groupby(["family","passed_session"],as_index=False).agg(sessions=("owner","nunique"),calls=("rid","size"),loads=("jobs","sum"),total=("loaded","sum"),tools=("returned","sum"))
    attributable["GiB"]=attributable.total/2**30
    burst=w[(w["mode"]=="native")&(w.gpu==48)&(w.cpu==24)&(w.observer==1)&(w.N>=0)].groupby(["B","N"],as_index=False).agg(short=("burst_pairs5ms","sum"),pairs=("gap_pairs","sum"),remote=("max_remote_requests","max"),local=("gpu_token_hit","median"),external=("cpu_token_hit","median"),fresh=("fresh_token_fraction","median"))
    peers=w[(w["mode"]=="native")&(w.gpu==48)&(w.cpu==24)&(w.observer==1)&(w.d2h_owner_coverage>=.99)&(w.h2d_owner_coverage>=.99)&(w.N>=0)]
    peers=peers.groupby(["B","N"],as_index=False).agg(n=("run","nunique"),requests=("calls","sum"),exposed=("peer_envelope_requests","sum"))
    ordered=ordering[(ordering["mode"]=="native")&(ordering.gpu==48)&(ordering.cpu==24)&(ordering.N>=0)] if len(ordering) else ordering
    fragments=entry_sizes[(entry_sizes["mode"]=="native")&(entry_sizes.gpu==48)&(entry_sizes.cpu==24)&(entry_sizes.N>=0)] if len(entry_sizes) else entry_sizes
    section("2　恢复机会、突发和工作流依赖",md(freq,{"B":"并发","N":"目标 token","req":"请求","candidates":"可追踪工具返回候选","loads":"其中实际加载","all_jobs":"全部请求的加载 job","GiB":"请求关联 H2D GiB"}),
        md(loads_by_delivery,{"final_usage":"有最终 token 用量","earlier_same_input":"同会话前序出现同一输入","requests":"64×16K 恢复请求","jobs":"加载 job","gib":"H2D GiB"}) if len(loads_by_delivery) else "",
        "输入摘要比较转发给模型的请求体。同一会话重复输入既可能由客户端重试产生，也可能来自工作流分支；摘要本身无法指认原因。最终用量来自响应末尾，表示观测到了模型输出的边界。",
        md(repeated,{"prior_same_usage":"前次有最终用量","previous_finished":"前次代理已结束","final_usage":"本次有最终用量","requests":"相同输入恢复请求","gib":"H2D GiB","gap_ms":"与前次间隔中位 ms","different":"输出摘要不同"}) if len(repeated) else "",
        "每个请求均配对本会话最近一次相同请求体。间隔从前一次代理结束到本次代理准备完请求体，负值表示交叠。只有两次均取得最终用量时，输出差异才可解释为不同的完整采样。请求级表含工作流分支、父事件和前一次请求 ID。",
        md(clocks,{"mode":"策略","rep":"种子","n":"前次已结束的恢复请求","linked":"有引擎时钟","first_positive":"首次查询即外部命中","relay":"代理间隔中位 ms","lookup":"引擎到达至首次连接器查询中位 ms","over":"首次查询超过 250 ms","late_GiB":"这些请求 H2D GiB","release":"前次实际释放可见"}) if len(clocks) else "",
        ("查询时钟取同一请求首次调用连接器的起点。250 ms 为本实验软保留期。引擎到达和查询之间的调度等待不能直接计作可消除损失。早期框架探针只包裹直接释放函数；原生异步调度还会在步骤完成后通过块池归还页面。缺少前次实际释放时刻的请求只进入到达与查询统计。"+link("reuse_lifetime.csv.gz","逐请求 GPU 释放、首次查询、窗口内全局淘汰及可见哈希重访")) if len(clocks) else "",
        "候选指同一会话工具结束后的下一次物理请求。LATS 的并行分支会穿插请求，因此这个口径只建立时间邻接。所有加载另外按请求 ID 与连接器 job 关联。突发统计采用同一波次内相邻加载提交相距不超过 5 ms 的对数；设备同时在搬运的判据另见 CUPTI。GPU 命中、CPU 外部命中与剩余需要计算的 token 以初次准入为准。剩余 token 含首次计算，严格重新计算另查抢占和页重访。",
        md(burst,{"B":"并发","N":"材料 token","short":"间隔 ≤5 ms 对数","pairs":"相邻恢复对","remote":"同时等 KV 请求峰值","local":"GPU 命中 token 比例","external":"CPU 命中 token 比例","fresh":"剩余计算 token 比例"}),
        md(peers,{"B":"并发","N":"材料 token","n":"高归属覆盖进程","requests":"请求总数","exposed":"与其他会话搬运区间相交的请求"}) if len(peers) else "",
        "其他会话的干扰暴露只在双向 job 归属率均至少 99% 的波次汇总。区间从 worker 开始提交到查询完成，可能包含排队和间隔。相交说明有干扰机会，实际延迟增加需要相同输出的前台对照。",
        md(ordered.groupby(["B","N","size_class"],as_index=False).agg(n=("rid","size"),polled=("last_poll","count"),mb=("load_bytes",lambda x:x.median()/2**20),during=("ongoing_long_at_arrival",lambda x:(x>0).sum()),submit=("ongoing_long_at_submit",lambda x:(x>0).sum())) if len(ordered) else ordered,{"B":"并发","N":"材料 token","size_class":"恢复量组","n":"请求","polled":"全部完成可见","mb":"恢复量中位 MiB","during":"到达落在其他长恢复区间","submit":"提交落在其他长恢复区间"}) if len(ordered) else "",
        ("短恢复按每请求总量 ≤16 MiB，长恢复按 ≥1 GiB，其余归中间组。每个长请求的区间从首次 worker 提交到最后一个作业被观测完成，只纳入全部作业都有结束观测的长请求。前台到达和恢复提交分别计时。"+link("restore_order.csv.gz","真实请求到达、前序恢复量组及重叠机会")) if len(ordered) else "",
        md(fragments.groupby(["bytes_per_entry"],as_index=False).agg(entries=("entries","sum"),waves=("run","nunique"),gib=("bytes",lambda x:x.sum()/2**30)) if len(fragments) else fragments,{"bytes_per_entry":"单个软件搬运条目 B","entries":"条目总数","waves":"独立服务进程","gib":"请求已归属 H2D GiB"}) if len(fragments) else "",
        ("条目来自真实连接器提交给搬运接口的地址与长度列表。逐页条目和 CUPTI 拷贝活动在批量 API 下可呈多对一，硬件描述符数未知。"+link("restore_fragments.csv","逐波次、逐大小的条目分布")) if len(fragments) else "",
        md(burst_attempts,{"rep":"诊断进程","service_completed":"服务正常结束","observed_long_requests":"单作业长恢复","opened_windows":"开启窗口","analyzed_windows":"完整窗口"}) if len(burst_attempts) else "",
        md(burst_windows.groupby("rep",as_index=False).agg(windows=("window","size"),eligible=("eligible_jobs","sum"),matched=("byte_matched_jobs","sum"),longs=("matched_longs","sum"),unique=("unambiguous_longs","sum")) if len(burst_windows) else burst_windows,{"rep":"诊断进程","windows":"长恢复触发窗口","eligible":"窗口内完整提交","matched":"唯一关联且字节相符","longs":"其中长恢复","unique":"计入时钟误差后仍无备选的长恢复"}) if len(burst_windows) else "",
        md(burst_windows.groupby("rep",as_index=False).agg(arr=("arrival_short_stamps","sum"),ain=("arrival_short_in_long","sum"),sub=("first_submit_short_stamps","sum"),sin=("first_submit_short_in_long","sum")) if len(burst_windows) else burst_windows,{"rep":"诊断进程","arr":"窗口内短恢复到达","ain":"落在已匹配长 H2D 活动内","sub":"窗口内短恢复提交","sin":"落在已匹配长 H2D 活动内的提交"}) if len(burst_windows) else "",
        ("工作流实际提出的大额恢复触发采样。逐作业关联要求完整提交、按时钟估计值有唯一 correlation ID 归属，并且搬运字节一致。计算短请求是否落入长拷贝时，另要求长作业在时钟误差范围内没有其他 H2D 提交能够容纳同一 API，并从活动两端扣除锚点误差。到达与提交分别计数，包含在窗口结束后才开始搬运的短请求。一次批量 API 可只对应一条 CUPTI 拷贝活动，内部描述符的执行次序和间隙未知。"+link("natural_cupti_windows.csv","窗口与覆盖率")) if len(burst_windows) else "",
        md(restore_cpu[restore_cpu.size_class=="long"].assign(mib=lambda d:d.bytes_p50/2**20,cpu_ms=lambda d:d.submit_cpu_p50_us/1000,p95_ms=lambda d:d.submit_cpu_p95_us/1000,wall_ms=lambda d:d.submit_wall_p50_us/1000),{"rep":"64×16K 原生观测进程","jobs":"单作业长恢复","mib":"体积中位 MiB","entries_p50":"软件条目中位","list_cpu_p50_us":"填表 CPU 中位 µs","cpu_ms":"后端调用 CPU 中位 ms","wall_ms":"后端墙钟中位 ms","p95_ms":"后端 CPU p95 ms"}) if len(restore_cpu) else "",
        ("原生 48 GiB GPU / 24 GiB CPU 的这组测量包裹后端调用，未开启 CUPTI。计时范围从进入实际搬运函数到它返回，填表计时单列。表中的 CPU 时间使用同一线程的时钟。"+link("native_restore_cpu.csv","分进程、分恢复大小的成本")) if len(restore_cpu) else "",
        md(burst_devices[burst_devices.size_class=="long"].groupby("rep",as_index=False).agg(n=("job","size"),api=("api_union_ms","median"),pre=("api_before_first_ms","median"),over=("api_own_copy_overlap_ms","median"),device=("copy_union_ms","median"),while_copy=("api_end_to_first_copy_us",lambda x:(x<0).sum())),{"rep":"独立 CUPTI 进程","n":"已匹配长恢复","api":"API 中位 ms","pre":"API 内首笔 H2D 之前中位 ms","over":"API 与自身 H2D 重叠中位 ms","device":"H2D 活动中位 ms","while_copy":"首笔 H2D 早于 API 返回"}) if len(burst_devices) else "",
        md(burst_devices[burst_devices.size_class=="long"].groupby("rep",as_index=False).agg(n=("job","size"),pre=("api_before_first_ms","median"),visible=("visible_before_first_ms","median"),uncovered=("uncovered_before_first_ms","median")),{"rep":"独立 CUPTI 进程","n":"匹配长作业数","pre":"API 内首笔 H2D 前时长中位 ms","visible":"其中可见设备活动中位 ms","uncovered":"其中无设备活动记录中位 ms"}) if len(burst_devices) else "",
        ("可见设备活动包括该进程记录的 kernel、各方向拷贝和显存填充。逐作业对重叠区间取并集，再跨作业分别取中位数。未被这些记录覆盖的时段可能包含驱动内部命令准备或依赖解析，硬件队列状态和实际可回收时间仍未知。"+link("natural_cupti_jobs.csv.gz","逐作业的 API、活动与时钟")) if len(burst_devices) else "",
        fig("long_restore_api","左图为原生引擎各独立进程的后端调用线程 CPU 中位时间。右图取首个捕获到长恢复的独立 CUPTI 进程，按提交先后显示最早十个单 API、单 H2D 活动且字节核对成功的长作业。每行单独以该 API 入口为时间零点。"),
        md(attributable,{"family":"工作流","passed_session":"通过任务验收","sessions":"会话","calls":"请求","loads":"恢复 job","GiB":"H2D GiB","tools":"可追踪工具返回"}),"模型请求完成、工具实际运行和任务答对分别计数。搜索工作流可以产生大量模型分支而始终没有成功执行工具。该组恢复对成功任务的代表性由上表限定。",
        fig("timeline","32×32K 一个完整闭环波次，横轴为同机单调时钟秒，纵轴为实际会话。"),
        fig("concurrency","64 和 128 路波次从首个会话开始至最后会话结束的状态变化。各条曲线在同一状态内按会话去重；一个 Agent 的并行模型请求和工具可以重叠。模型曲线包括服务排队。"),
        link("timeline.csv.gz","各会话精确区间")+" · "+link("requests.csv.gz","请求来源和输出摘要")+" · "+link("transfers.csv.gz","逐 job 字节与调度事件")+" · "+link("fragments.csv.gz","软件传输条目粒度"))
aud=w[w.N.isin([-1,-4])].copy()
aud["protocol"]=aud.N.map({-1:"自由文本",-4:"工具及答案格式受约束"})
free=aud[(aud.N==-1)&(aud["mode"]=="native")&(aud.gpu==48)&(aud.cpu==24)&(aud.observer==0)]
structured=aud[(aud.N==-4)&(aud["mode"]=="native")&(aud.gpu==48)&(aud.cpu==24)&(aud.observer==0)]
structured_complete=structured.dropna(subset=["external_hit_tokens","external_query_tokens","store_GiB","passed"])
structured_observed=aud[(aud.N==-4)&(aud["mode"]=="native")&(aud.gpu==48)&(aud.cpu==24)&(aud.observer==1)].dropna(subset=["observed_candidates","restored_candidates"])
source_groups=["protocol","mode","B","observer"]
source_slo=read("source_slo_sessions.csv.gz")
source_slo_rows=[]
if len(source_slo):
    for (b,rep),paired in source_slo[source_slo.observer.eq(0)].groupby(["B","rep"]):
        passed=paired[paired.exact & paired.gpu_success & paired.native_success]
        delta=(passed.gpu_tct_ms-passed.native_tct_ms)/1000
        summary=dict(B=b,rep=rep,total=len(paired),exact=paired.exact.sum(),passed=len(passed),
                     faster=(delta<0).sum(),delta_s=delta.median())
        for seconds in (60,180):
            gpu_hit=passed.gpu_tct_ms.le(seconds*1000)
            native_hit=passed.native_tct_ms.le(seconds*1000)
            summary["gain"+str(seconds)]=(gpu_hit & ~native_hit).sum()
            summary["loss"+str(seconds)]=(native_hit & ~gpu_hit).sum()
        source_slo_rows.append(summary)
source_slo_summary=pd.DataFrame(source_slo_rows)
source_slo_note=""
if len(source_slo_summary):
    for b,points in source_slo_summary.groupby("B"):
        source_slo_note+=(f"{int(b)} 路的 {len(points)} 个进程对中，{int(points.passed.sum())} 个任务在两组均答对且完整输入输出相同。"
                          f"关闭 CPU KV 搬运后，60 秒 SLO 新增达标 {int(points.gain60.sum())} 个、失去达标 {int(points.loss60.sum())} 个，"
                          f"180 秒 SLO 分别为 {int(points.gain180.sum())} 和 {int(points.loss180.sum())} 个。")
section("3　原始任务与源码工具形成的上下文",
    "新增的源码导航 Agent 在实际 vLLM 模块里寻找指定函数的参数，模型先选阅读或符号查找工具，随后消费真实源码，经语法编译后再给最终答案。上下文长度由所读模块与函数决定。原生历史工作流继续运行冻结检索及 LabelPack 任务。SLO goodput 定义为语义通过且完整 TCT 在 60 或 180 秒内的任务数除以整波秒数。请求级 TTFT 只使用实际流首内容，ITL 只统计有 token 计数且相邻计数增加一个的输出。表中实际输入长度按每波请求取中位。",
    (f"在固定 48 GiB GPU 池、24 GiB CPU 池、原生策略的自由文本正常运行中，{fmt(free.run.nunique())} 个独立服务进程共承载 {fmt(free.sessions.sum())} 个会话和 {fmt(free.calls.sum())} 次请求。{fmt(free.external_query_tokens.sum(min_count=1))} 个外部缓存查询 token 中，命中 {fmt(free.external_hit_tokens.sum(min_count=1))} 个。D2H 整波流量累计 {fmt(free.store_GiB.sum(min_count=1)/1024)} TiB，严格验收通过 {fmt(free.passed.sum())} 个会话。") if len(free) else "",
    (f"同样容量下，结构化输出的源码任务在 {structured.run.nunique()} 个独立正常进程中完成了 {len(structured)} 个波次。{int(structured.sessions.sum())} 个会话共发出 {int(structured.calls.sum()):,} 次请求，其中 {int(structured.passed.sum())} 个会话通过严格答案验收。累计查询外部缓存 {int(structured.external_query_tokens.sum()):,} 个 token，命中 {int(structured.external_hit_tokens.sum()):,} 个，同时向 CPU 写回 {structured.store_GiB.sum()/1024:.2f} TiB。查询计数和写回字节均按完整波次计量，覆盖成功及失败会话。写回对后续波次的命中贡献及对当前任务延迟的影响还需分别验证。") if len(structured) and len(structured_complete)==len(structured) else "",
    (f"另一组独立引擎观测覆盖 {len(structured_observed)} 个完整的结构化源码波次。{int(structured_observed.tool_candidates.sum())} 次可追踪工具返回后的下一条模型请求中，{int(structured_observed.observed_candidates.sum())} 次有缓存查询记录，{int(structured_observed.restored_candidates.sum())} 次关联到实际 KV 加载。该计数仅用于核实恢复发生的位置。"+link("requests.csv.gz","逐请求查询与加载记录")) if len(structured_observed) else "",
    md(aud.groupby(source_groups,as_index=False).agg(process=("run","nunique"),sessions=("sessions","sum"),prompt=("actual_prompt_p50","median"),loaded=("load_GiB","median"),written=("store_GiB","median"),slo=("goodput180","median")) if len(aud) else aud,{"protocol":"输出协议","mode":"策略","B":"并发","observer":"引擎观测","process":"进程","sessions":"会话","prompt":"实收 token","loaded":"H2D GiB","written":"D2H GiB","slo":"成功任务／秒（180 s）"}),
    "源码任务预先定义的主指标要求只返回正确标识符。复核原始输出发现部分回答有 Answer 前缀或引号，因此另报事后确定的单行格式归一得分。首行答对但随后继续生成也单列，均不回填严格 goodput。未明确选出单一工具时，客户端默认读取模块。",
    "格式受约束的对照使用同一模型与源码，工具选择限制为两个真实工具，最终输出限制为整个模块的全部形参名。选项集合独立于目标函数及答案。中间分析、检索内容和后续到达继续闭环。",
    md(aud.groupby(source_groups,as_index=False).agg(sessions=("sessions","sum"),strict=("passed","sum"),wrapped=("source_wrapped",lambda v:v.sum(min_count=1)),first=("source_first_correct",lambda v:v.sum(min_count=1)),explicit=("source_explicit_choice",lambda v:v.sum(min_count=1))) if len(aud) else aud,{"protocol":"输出协议","mode":"策略","B":"并发","observer":"引擎观测","sessions":"源码任务","strict":"严格通过","wrapped":"完整单行归一通过","first":"首行归一通过","explicit":"模型明确选工具"}),
    source_slo_note,
    md(source_slo_summary,{"B":"并发","rep":"种子","total":"配对会话","exact":"完整输入输出相同","passed":"其中双方答对","faster":"其中 GPU-only 更快","delta_s":"答对者 TCT 差值中位 s","gain60":"新增 60 s 达标","loss60":"失去 60 s 达标","gain180":"新增 180 s 达标","loss180":"失去 180 s 达标"}) if len(source_slo_summary) else "",
    ("此表只用正常进程，对比同一 LBHNC 布局与 GPU 池中的原生 Offload 和 GPU-only。差值取 GPU-only 减原生，每个会话要求全部中间请求、工具返回后的输入及输出摘要依次相同。个体提前或延后包含同波其他会话引起的批次变化和时序波动。上表的整波 goodput 使用所有任务和实测波长。"+link("source_slo_sessions.csv.gz","逐任务通过状态、配对资格与两组绝对 TCT")) if len(source_slo_summary) else "",
    link("sessions.csv.gz","逐会话 TCT、工具及等待时间"))
capacity_keys=["rep","B","N","gap","wait","observer"]
automatic=w[w["mode"]=="auto"]
explicit=w[(w["mode"]=="native")&(w.gpu==48)&(w.cpu==24)]
capacity_pairs=automatic.merge(explicit,on=capacity_keys,suffixes=("","_fixed"),validate="one_to_one") if len(automatic) else pd.DataFrame()
strict=protocols[protocols.protocol_pass & (protocols.observer==0)].copy() if len(protocols) else protocols
if len(strict):
    strict["store_delta"]=strict.store_GiB-strict.ref_store_GiB
    strict["traffic_delta"]=strict.load_GiB-strict.ref_load_GiB
    strict["goodput_delta"]=strict.goodput180-strict.ref_goodput180
    strict=strict.groupby(["mode","ref_mode","B","N"],as_index=False).agg(n=("rep","nunique"),matched=("matched","sum"),
            total=("sessions","sum"),d2h=("store_delta","median"),h2d=("traffic_delta","median"),
            tct=("tct_delta_ms","median"),goodput=("goodput_delta","median"))
section("4　装机版本、强基线及补丁",
    ("在同一个移植版 PR #70741 内，将每次提交上限从 8,192 调至 1,024，同时将在途上限从 16,384 调至 4,096，单位均为软件搬运条目。两臂核对实际导入的 worker 模块 SHA、H2D handler 限额、启动参数、输入生成脚本、种子、前序波次和试验顺序。长短恢复字节、整波写回字节与逐槽生成长度也须一致。固定长度组保留逐 token 输出有差异的槽位；相同输出组要求整组所有 token 一致。表中时间为较小限额减默认限额的进程配对均值。两项限额共同改变，单项作用仍待区分。"+preset_note+link("preset_pairs.csv","每个种子的两臂绝对时间、字节与所有核验项")) if len(preset) else "",
    md(preset[preset.observer.eq(0)].assign(cohort=lambda d:d.cohort.map({"fixed_length":"固定输出长度","identical_tokens":"输出逐 token 相同"})),{"mode":"较小限额","reference":"参照限额","B":"前台请求","cohort":"配对条件","processes":"独立进程","delta_long_ms":"长恢复工具至首 token 差 ms","delta_short_ms":"短恢复工具至首 token 差 ms","delta_short_ttft_ms":"短请求 TTFT 差 ms","delta_wave_ms":"前台整波差 ms","delta_itl95_ms":"前台请求 p95 ITL 差 ms"}) if len(preset) else "",
    fig("paired_preset_tradeoff","每个点为一个进程种子的配对差值。横轴向右表示前台整波变慢，纵轴向上表示短恢复方在工具返回后更晚收到首 token。空心点表示至少一个槽位的输出序列发生变化。"),
    ("8 路 Decode 配有 2 GiB 和 16 MiB 恢复。16 路混合负载配有 4 GiB 和 128 MiB 恢复。两种工况均在工具返回后启动长短请求，短请求的发送线程额外等待 4 或 6 ms。TTFT 自各请求发出起算，前台整波自最早前台请求发出计至最后一个结束。区间按独立进程计算。"+link("preset_intervals.csv","分组均值、样本量与进程间 95% 区间")) if len(preset) else "",
    "装机 vLLM 为 0.34.0，wheel 内嵌版本为 g62d4bc3c7。服务使用的上游提交为 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca。四个补丁分别保存安装适配及独立运行结果。CUDA 微基准由 nvcc 12.8.93 编译。[vLLM 装机提交](https://github.com/vllm-project/vllm/commit/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)",
    "H100 PCIe 81,559 MiB，PCIe Gen5 ×16，驱动 570.124.06，单 NUMA 节点的 AMD Ryzen 9 9950X，16 核 32 线程。模型服务使用 CUDA 13 兼容运行时、BF16、原生前缀缓存、异步调度及 CUDA Graph。页大小为 16 token，完整模型每页 2 MiB。48 GiB 对照显式固定 GPU 池，auto 条件由框架核定容量。采样回传使用原生独立输出流。[平台实测](raw/platform.txt) · [历史环境及工具链](../lifecycle/REPRODUCE.md)",
    "| PR | 2026-12-09 复核的上游状态 | 单卡消融路径 |\n|---|---|---|\n"+"\n".join(f"| [#{p['number']}]({p['url']}) | {p['state']}，合并 {fmt(p['merged'])} | "+{65519:"按步限制提交的软件条目",66511:"单卡直接布局的 DMA／Triton 启动校准",69923:"单卡 MRV2 关键批元数据的 SM 复制",70741:"按步提交及未完成条目上限"}[p["number"]]+" |" for p in ports),
    "原生对照包括同步预算、GPU-only 重算、异步加载请求数上限与 CPU 写回门槛。250 ms 软 TTL 给最近释放的有效页租约，最多占池的八分之一，低余量时主动解除。[上游状态](upstream/pulls.json) · [工作树和运行补丁](raw/ports.json)",
    "GPU 上的层与块维度顺序和 CPU 页格式是两个开关。装机原生 OffloadingConnector 在本模型上默认选择层优先 LBHNC。canonical_layout 改变 CPU 页格式和地址列表生成方式，实测 canonical 服务仍报告 LBHNC。跨层对照使用框架的 VLLM_KV_CACHE_LAYOUT=BLHNC，要求启动日志确认块优先布局。对可用进程另存连接器注册区域数、每个区域的页字节数和实际 H2D 条目，以检验框架是否将多层归并成一次提交。CPU canonical 与直接布局的隔离对照均使用 mp executor。[装机 GPU 布局定义](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/kv_cache_layout.py) · [CPU 地址生成实现](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/kv_offload/cpu/gpu_worker.py)",
    "GPU-only 早期服务自动选择 LBNHC，而有 CPU Offload 的原生服务使用 LBHNC。两者比较可以衡量整组配置的取舍。gpumatched 使用 LBHNC 并关闭 CPU KV 搬运，同一任务的输入、GPU 池和前序波次另行配对，用于隔离写回与恢复策略。",
    md(layouts[layouts.completed & layouts["mode"].isin(["native","gpu","gpumatched","canonical","mpdirect","blockmajor","blockverify"])].groupby(["mode","gpu_layout","attention_backend","executor_argument"],as_index=False).agg(n=("run","nunique")),{"mode":"策略","gpu_layout":"实选 GPU 维序","attention_backend":"Attention 后端","executor_argument":"执行器设置","n":"完成进程"}) if len(layouts) else "",
    link("layout_runtime.csv","逐进程布局、实测区域、片段和内容校验") if len(layouts) else "",
    md(capacity_pairs,{"rep":"进程编号","B":"并发","N":"材料 token","observer":"观测","effective_gpu_GiB":"自动池实际 GiB","load_GiB":"自动 H2D GiB","load_GiB_fixed":"固定池 H2D GiB","store_GiB":"自动 D2H GiB","store_GiB_fixed":"固定池 D2H GiB","passed":"自动通过任务","passed_fixed":"固定池通过任务"}) if len(capacity_pairs) else "",
    "自动池使用引擎启动日志的实际 token 容量换算。每行与相同任务种子、相同 CPU 池的显式 48 GiB 运行配对。策略改变后闭环会话可能分支；同一任务完整输入输出相同的数量见策略配对表。" if len(capacity_pairs) else "",
    ("上表按相同种子和负载并列展示容量工况。部分早期进程的最大模型长度、代理连接池或前序波次不同。严格策略对照另外核对全部服务启动参数（仅去除实验主动改变的选项）、客户端连接上限及空闲复用时间、进程内前序波次。后续到达仍由工作流决定。"+link("protocol_pairs.csv","逐种子设置、差异及配对结果")) if len(protocols) else "",
    md(strict,{"mode":"干预","ref_mode":"同配置参照","B":"并发","N":"材料 token","n":"正常进程对","matched":"完整输出匹配","total":"会话数","d2h":"写回变化 GiB","h2d":"恢复变化 GiB","tct":"匹配 TCT 变化 ms","goodput":"整波成功任务变化／秒"}) if len(strict) else "",
    ("表中差值按种子取中位。另表给出独立进程配对差值均值、每项有效种子数及双侧 95% t 区间；同一进程内的会话不另计为独立重复。"+link("protocol_intervals.csv","同配置策略对照的进程间区间")) if (t/"protocol_intervals.csv").exists() else "",
    md(calibration,{"rep":"独立进程","observer":"重型观测","entry_bytes":"校准片段 B","startup_ms":"启动校准 ms","selected":"实选路径","default":"原默认路径","comparison":"Triton 与 DMA 对照"}) if len(calibration) else "",
    link("runtime_modules.csv","运行进程实际加载的源码 SHA-256 及运行时参数") if len(modules) else "",
    md(slices.groupby("mode",as_index=False).agg(jobs=("job","size"),largest=("entries","max"),prior=("prior_inflight_entries","max")) if len(slices) else slices,{"mode":"策略","jobs":"已归属的提交片段数","largest":"单次最多软件条目","prior":"提交前已登记在途软件条目峰值"}) if len(slices) else "")
section("5　长短恢复仲裁、提交与有效带宽",
    replicated_wait,
    ("**短恢复在软件提交之前就可能排在长恢复之后。** 首次观测使用种子 3。"+pending_note+"这些绝对时间用于定位等待发生的阶段。常规性能分布见第 4 节。") if pending_note else "",
    fig("pending_queue_timeline","三个独立种子的主机时间线。零点为短作业的 worker 搬运入口成功返回。橙色短线表示长作业在队首发出下一段、且后方仍有等待作业的时刻。蓝色菱形为短作业首次进入搬运后端。时间相近的多段可能在图中重合。"),
    md(pending[pending.verified & pending.B.isin([8,16])].sort_values(["B","mode","rep"]),
       {"mode":"补丁与限额","rep":"观测种子","B":"前台请求","short_host_wait_ms":"短作业提交前等待 ms","long_slices":"长作业总段数","long_slices_in_wait":"窗内完整长提交","long_slices_with_one_follower":"其中队首后尚有一个作业","long_backend_union_in_wait_ms":"窗内完整长提交的后端调用并集 ms","tool_to_short_token_ms":"工具返回至短作业首 token ms","host_wait_pct":"提交前等待占比 %"}) if len(pending) else "",
    (pending_counts+"按请求追踪长、短异步作业的全部软件片段，核对连续偏移、每次后端调用的条目数和字节数、成功完成回执及整组 H2D 计数。两个移植版均从软件队首取片段，长作业的剩余条目提交完毕才移出队首。每次观测同时记录队首后还有几个作业。该时间窗结束时短作业才进入自己的首个搬运后端调用。窗内还包含其他 worker 工作、轮询及在途预算等待，实际可回收的时间需要仲裁干预验证。Copy Engine 内部的排队顺序仍未知。"+link("software_pending_waits.csv","逐长短对的原始时钟与核验结果")+" · [#70741 装机移植代码](raw/runtime-70741.patch) · [#65519 装机移植代码](raw/runtime-65519.patch)") if len(pending) else "",
    md(preset_diagnostics.sort_values(["B","rep"]),{"rep":"#70741 观测种子","B":"前台请求","default_wait":"默认提交前等待 ms","short_host_wait_ms":"中等限额提交前等待 ms","extra_store_mib":"中等减默认写回 MiB","differing_slots":"输出有差异的请求","fixed_length_audited":"等长、等搬运与协议核验","audited":"另要求全输出相同"}) if len(preset_diagnostics) else "",
    ("8 路的首次观测中整波写回量存在差异，16 路的首次观测中存在输出差异。跨设置的耗时差还会受到批次和写回的影响。首次定位后，为这两个设置预定了种子 0 和 1 的独立复核，按相反的设置顺序运行。上表只列已取得双方完整提交轨迹的种子。"+link("preset_pairs.csv","逐种子的搬运字节、输出与服务设置")) if len(preset_diagnostics) else "",
    md(wait_summary,{"B":"前台请求","condition":"时间差的纳入条件","wait_seeds":"种子","wait_processes":"进程对","wait_confirmations":"其中预定复核","wait_increases":"中等限额更慢","delta_host_wait_ms":"中等减默认的等待均差 ms","host_wait_low":"95% 下界","host_wait_high":"95% 上界"}) if len(wait_summary) else "",
    ("以上区间以独立进程对为单位。首次定位与随后复核的种子均列出，相同输出的严格子集可能较小。三组筛选都要求相同的程序、输入生成方式、前序波次、输出长度、H2D 字节、实测装机限额和两个作业的完整时钟链。只有至少三个独立进程对才计算 95% t 区间。其分母包含首次观测，因此该区间是描述性的。"+link("preset_intervals.csv","各筛选条件的均差及区间")) if len(wait_summary) else "",
    "传输片段、批量 API 的条目数与已提交组数分别改变。长短请求使用非阻塞 CUDA 流，共用事件时钟；实际发起时刻决定是否落在长传输期间。每种短请求有单独运行的延迟参照。设备 Event 包围的流区间包含前置依赖和空隙，真实 memcpy 活动与 NVTX 窗口另存。吞吐以十进制 GB/s 报告。",
    f"已校验仲裁计时 {len(arb):,} 次。下表取固定 1 GiB 长任务、2 MiB 短任务和 64 KiB 条目。较高带宽、更少生产线程时间及较低短请求 p95 构成三目标 Pareto 前沿。",
    md(pareto[pareto.front==True].sort_values("short_p95_us") if len(pareto) else pareto,{"mode":"接口 0/1/2","group":"条目／组","depth":"在途组上限","n":"实际重叠到达","bw":"长任务 GB/s","cpu_us":"生产线程 µs","short_p95_us":"短任务 p95 µs"}),
    fig("pareto","吞吐、生产线程开销和短请求延迟；黑边为三目标非支配点。"),fig("fairness","不同长短大小的实际短请求延迟放大。"),
    issuer_example,
    md(issuer.assign(direction=issuer.dir.map({0:"H2D / H2D",1:"D2H / D2H",2:"H2D / D2H",3:"D2H / H2D"}),KiB=issuer.frag/1024) if len(issuer) else issuer,{"direction":"长／短方向","KiB":"条目 KiB","depth_MiB":"在途预算 MiB","processes":"进程","dispatch_delta_us":"发起时刻变化 µs","after_call_delta_us":"调用入口至完成变化 µs","finish_delta_us":"预定到达至完成变化 µs","finish_ci_low_us":"进程均值 95% 下界","finish_ci_high_us":"上界"}) if len(issuer) else "",
    ("上表比较独立短请求提交线程相对共用长请求提交线程的变化，负值表示提前。固定长搬运 1 GiB、短搬运 16 MiB、每组 32 个条目、最多四组在途。两个方案均从各次主机时间锚点按相同延迟释放短请求。每个进程先对两种方案各自三次测量取中位数并配对，再跨进程取均值。各列分别取中位数，分项不必相加等于总差。区间反映进程间波动，各进程的跨时钟误差范围另列。改变条目大小也改变了字节预算。"+link("issuer_pairs.csv","逐进程差值及计时界限")) if len(issuer) else "",
    "接口 0/1/2 依次为逐条 DMA、批量 API 和预实例化 Graph。深度 0 表示生产线程可持续向流提交。小请求发起晚、提交函数阻塞和已入流后的等待分别计时，不能据此单独识别 Copy Engine 内部优先级或 FIFO。[复现入口](src/arbitration.cu)",
    "以真实长恢复中观察到的 971 个 2 MiB 页为例。针对相同的 2,036,334,592 字节，独立对照调用装机 vLLM 搬运算子，保持主机页到 GPU 目标页的对应关系和输入内容相同，分别使用 31,072 个 64 KiB 条目或 971 个 2 MiB 条目。原生 H2D 允许 ANY 源访问顺序，另测 STREAM。两组延时条件执行同一辅助 kernel，其中一组让拷贝流等待完成事件，另一组让两条流独立运行。每次 GPU 输出均逐字节核对。延时 kernel 模拟显式流依赖，驱动内部状态未知。",
    md(backend,{"fragment":"条目字节","access_order":"源访问顺序","dependency":"流依赖","n":"独立进程","cpu_ms":"后端线程 ms","wall_ms":"后端墙钟 ms","gate_ms":"辅助流事件区间 ms","gate_counts":"算子返回后首次查询时辅助事件已完成／试验","finish_ms":"共同设备起点至拷贝后事件 ms"}) if len(backend) else "该对照已排入串行队列。",
    backend_interpretation,
    ("每个条件取同一进程三次随机顺序试验的中位数。下表文件报告 64 KiB 减 2 MiB 的进程内差值，以及依赖条件减独立流条件的差中差。设备完成时间从计时参考事件起算，包含前序依赖、提交影响和实际传输。"+link("backend_contrasts.csv","按源访问顺序和依赖条件配对的均值与区间")) if len(backend_deltas) else "",
    link("backend_dependency.csv","每次试验的主机 CPU、墙钟、设备事件和内容校验") if len(backend) else "",
    ("以逐方向字节数对照已校验的真实搬运量。只有两个方向均匹配时才计算内部空隙与可见活动占比。系统内置 Nsight Systems 2024.6 对初次批量 API 的六个范围仅登记了普通短拷贝，无法据此估计整个长传输的空闲时间。"+link("nsys_ranges.csv","活动覆盖与字节核对")) if len(hw_ranges) else "")
section("6　D2H 写回、Token ID 与前台干扰",
    "受控后台按方向、写回片段和在途数量向真实模型 worker 的 CUDA 流提交。前台请求的输出 token 序列逐个校验，恢复方加入计算批次的代价另行测量。采样结果的关键 D2H 通过实际 AsyncOutput 的张量身份、API 时间区间和 CUPTI correlation ID 关联。",
    md(critical[(critical.field=="sampled_token_ids")&(critical["mode"]=="native")].groupby("tag",as_index=False).agg(count=("bytes","size"),api=("api_us","median"),submit=("api_start_to_device_us",lambda a:a.quantile(.95)),device=("device_us","median")) if len(critical) else critical,{"tag":"采样窗口","count":"匹配 token 回传","api":"API 中位 µs","submit":"API 起点至设备开始 p95 µs","device":"设备拷贝中位 µs"}),
    md(duplex[duplex["mode"]=="native"],{"tag":"采样窗口","h_ms":"H2D 活动并集 ms","d_ms":"D2H 活动并集 ms","overlap_ms":"设备同时双向 ms"}) if len(duplex) else "",
    "对每次 token 回传，从 memcpy API 返回计至设备开始执行。将这段时间分别与同向大块写回、GPU kernel 的设备活动区间求交。每个采样窗先核对第 1 至第 20 步提交的写回字节与 CUPTI 观测字节，同时核对片段大小、方向及独立 stream。下表按进程计算每条消息等待期间的写回重叠时长 p95，列出各进程范围。末两列为各进程按消息累计的写回重叠时长中，同时有 kernel 执行的比例。"+link("critical_output.csv.gz","逐次关键回传、CUPTI 关联与设备区间"),
    md(write_overlap,{"mode":"策略","host_tools":"运行 CPU 工具","direction":"后台方向","processes":"进程","count":"匹配 token 回传","exposed":"与写回重叠次数","low":"进程内 p95 最小 µs","high":"p95 最大 µs","kernel_low":"同时有 kernel 最小 %","kernel_high":"最大 %"}),
    write_observation+"仅凭同时有 kernel 执行，无法确定该 kernel 是否为此条消息的生产者，也无法把这段时间归因于复制引擎阻塞。",
    "补充诊断进程在 AsyncOutput 入口的主流、输出流原生等待后的 token 拷贝前后各记录一个 CUDA Event，在原生输出完成后回读。输出流两事件间隔涵盖复制执行、设备调度以及主机发出后继操作的空隙。表内每列独立计算 p95。" if len(ready_stats) else "",
    ("8 路 Decode 的完整 sampled-token 消息为 64 B。按同一种子在默认输出流和优先级设为 −1 的输出流上分别开启后台 D2H，"
     "每次都减去同一服务关闭写回时的 p95。四个窗口使用相同输入程序，按槽核对 64 个输出 token 和输出摘要。"
     "还要求两侧后台写回字节相同、内容抽查通过、CUPTI 字节与提交量相符。主流标记至小消息拷贝后计时，保留实际流依赖。"
     "各进程先算 p95，再作差。负交互值表示在该种子上，开启写回带来的时间增量在高优先级输出流上较小。"
     +link("output_interactions.csv","四个窗口的完整消息数、写回字节、输出匹配及各段计时")) if len(output_pairs) else "",
    md(output_pairs,{"rep":"种子","exact_slots":"四组输出一致槽位／8","matched":"字节及协议也匹配","native_delta_ready":"默认流写回增量 µs",
        "priority_delta_ready":"高优先级流写回增量 µs","interaction_ready":"主流至拷贝后交互 µs","interaction_stream":"输出流拷贝前后交互 µs"}) if len(output_pairs) else "",
    ready_verdict,
    ("以上是带 CUDA Event 和 CUPTI 的诊断进程。测得的额外时间含设备排队与流等待，仅凭这一差值无法确定复制引擎的硬件优先级。"
     "进程间区间只在同方向、同字节和全部输出均核对的种子达到三次时给出。"
     +link("output_intervals.csv","配对进程的效应范围和 95% t 区间")) if len(output_intervals) else "",
    md(ready_stats,{"mode":"输出流策略","rep":"进程编号","direction":"后台方向","count":"关联回传","main":"主流至拷贝前 p95 µs","copy":"拷贝前至拷贝后 p95 µs","total":"主流至拷贝后 p95 µs","device":"CUPTI 拷贝 p95 µs"}) if len(ready_stats) else "",
    md(fg[(fg.B==16)&(fg.tools==0)&(fg.observer==0)&(fg.exact==True)].groupby(["mode","direction","frag","depth"],as_index=False).agg(procs=("rep","nunique"),pairs=("slot","size"),tct=("dtct","median"),itl=("ditl95","median")) if len(fg) else fg,{"mode":"输出策略","direction":"后台","frag":"片段 MiB","depth":"深度","procs":"进程","pairs":"匹配请求","tct":"请求完成差 ms","itl":"请求 p95 ITL 差 ms"}),
    fig("foreground","三次独立前台进程的匹配请求 ITL 变化。"),
    "整波两个方向的字节数分别计入流量；设备上实际双向同时搬运的时长按 H2D 与 D2H 区间并集求交。准入及传输差值均保留正、负样本。")
pressure=w[w.observer==1].groupby(["mode","gpu","B","N"],as_index=False).agg(r=("run","nunique"),ref=("max_remote_GiB","max"),new=("max_new_GiB","max"),prem=("preemptions",lambda s:s.sum(min_count=1)),peak=("batch_peak","max"))
lease_rows=w.dropna(subset=["ttl_peak_pages"]).copy() if "ttl_peak_pages" in w else pd.DataFrame()
if len(revisits):
    revisits["call_checked_pages"]=revisits.tested.where(revisits.async_alloc_evictions.notna(),0)
    revisits["affected_job"]=revisits.async_alloc_evictions.gt(0).astype(float).where(revisits.async_alloc_evictions.notna())
if len(lease_rows):
    lease_rows["peak_MiB"]=2*lease_rows.ttl_peak_pages
    lease_rows["mean_MiB"]=2*lease_rows.ttl_page_seconds/lease_rows.wall_s
    lease_rows["active_pct"]=100*lease_rows.ttl_active_seconds/lease_rows.wall_s
reservation=read("reservation_interactions.csv")
quartets=reservation[reservation.protocol].copy() if len(reservation) else reservation
quartet_status=""
reservation_result=""
attributed=[]
if len(quartets):
    for quartet in quartets[quartets.observer.eq(1)].to_dict("records"):
        for mode in ("cascadebase","cascadecap","cascadeblock","cascadeblockcap"):
            checked=quartet.get(mode+"_checked_restore_jobs")
            if pd.isna(checked):continue
            total=quartet[mode+"_load_GiB"]
            cross=quartet[mode+"_cross_session_pages_GiB"]
            attributed.append(dict(rep=quartet["rep"],mode=mode,jobs=checked,total=total,
                linked=quartet[mode+"_linked_pages_GiB"],direct=quartet[mode+"_allocator_pages_GiB"],
                cross=cross,pct=100*cross/total if total>0 else None,
                readers=f"{int(quartet[mode+'_cross_readers'])}/{int(quartet[mode+'_calls'])}",
                sessions=f"{int(quartet[mode+'_cross_sessions'])}/{int(quartet['B'])}"))
    normals=quartets[quartets.observer.eq(0)]
    if len(normals):
        k=normals.rep.nunique()
        quartet_status=(f"当前有 {k} 个正常运行种子完成全部四组。"
                        f"四组共用的完整输入输出匹配集为 {int(normals.matched.sum())}/{int(normals.sessions.sum())} 个会话，"
                        f"其中四组均通过任务验收的有 {int(normals.matched_passed.sum())} 个。")
        if k<3:quartet_status+="此轮尚不足以计算三次独立重复的交互项区间。"
    observed=quartets[quartets.observer.eq(1)]
    if len(observed)>=3 and len(normals)>=3:
        layers=[("按层","cap_layer"),("按块","cap_block")]
        for label,col in layers:
            delta=observed[col+"_cross_session_pages_GiB"].dropna()
            if len(delta)!=len(observed):continue
            normal_load=normals[col+"_load_GiB"].dropna()
            peak=observed[col+"_max_new_GiB"]
            ref="cascadebase" if col=="cap_layer" else "cascadeblock"
            baseline=observed[ref+"_cross_session_pages_GiB"]
            reduction=-100*delta/baseline.where(baseline.gt(0))
            reservation_result+=(f"{label}布局有 {int(peak.lt(0).sum())}/{len(peak)} 个观测种子在开启限额后降低了等待新页峰值，"
                f"{int(delta.lt(0).sum())}/{len(delta)} 个种子降低了已辨认的跨会话再加载字节。"
                f"正常进程的整波 H2D 差值范围为 {fmt(normal_load.min())} 至 {fmt(normal_load.max())} GiB。")
            if reduction.gt(0).all():
                reservation_result+=f"该布局已辨认的跨会话再加载字节减少 {fmt(reduction.min())}% 至 {fmt(reduction.max())}%。"
        if reservation_result:
            reservation_result+=("对每个种子的全部 H2D 同时计入其他原因触发的恢复。正常进程中，"
                f"四种策略均通过严格答案验收且输出匹配的会话共 {int(normals.matched_passed.sum())} 个。"
                "这些限制决定了能从局部页流量推断多少成功任务收益。")
section("7　等待恢复的显存、淘汰与级联",
    ("同一任务种子独立启动四次服务，分别在按层布局（LBHNC）与按块布局（BLHNC）中开关 2 GiB 的新取页占位限额。"
     "准入时，在已有等待作业的新取页上加本次外部命中预计需要的页。没有已占位新页时允许单个超大作业前进。"
     "超限请求留在原生等待队列，后续调度重新检验资格，通过后才分配目标地址。"
     "该对照测的是延后整项恢复准入，未单独测量已提交 DMA 的目标页重绑定。"
     "在每种布局下先算开限额减默认，再从按块布局的变化中减去按层布局的变化。H2D、D2H 和整波时间使用各波全部工作。"
     "任务 TCT 只纳入四次完整请求序列逐次输入输出都相同的会话，对每个会话先作两次差分，再取种子内中位数。"
     "闭环分支、实际批次及服务时序可以随干预改变。正的交互项表示开限额对该指标的增量在按块布局下更大。"+quartet_status) if len(quartets) else "",
    md(quartets,{"rep":"种子","observer":"引擎观测","matched":"四组相同完整会话","sessions":"会话","matched_passed":"其中四组均答对",
        "cap_layer_load_GiB":"按层限额 ΔH2D GiB","cap_block_load_GiB":"按块限额 ΔH2D GiB","interaction_load_GiB":"H2D 交互 GiB",
        "interaction_store_GiB":"D2H 交互 GiB","interaction_wall_s":"整波交互 s","tct_interaction_ms":"同会话 TCT 交互 ms"}) if len(quartets) else "",
    md(pd.DataFrame(attributed),{"rep":"观测种子","mode":"策略","jobs":"分配与加载均核实的作业","total":"整波 H2D GiB",
        "linked":"核实作业合计 GiB","direct":"异步分配淘汰后再加载 GiB","cross":"其中跨会话 GiB","pct":"跨会话字节占整波 H2D %",
        "readers":"跨会话再加载请求／全部请求","sessions":"涉及会话／全部会话"}) if attributed else "",
    fig("reservation_cascade","64×16K 独立观测进程。每条线连接同一种子、同一布局关闭和开启 2 GiB 限额的结果。左图为等待恢复的新取页峰值，中图只计已核实的跨会话再加载，右图为整波 H2D。各图纵轴范围不同。") if attributed else "",
    reservation_result,
    ("跨会话列要求两个可识别的不同 Agent 会话。前一会话的异步恢复分配淘汰该页，后一会话查询同一前缀页，"
     "对应 H2D 作业的提交量与完成量逐字节相符。按实际加载次数累计，同一页再次传输会再次计量。"
     "不同策略下，可关联的作业覆盖率和实际请求进度都会改变。该列给出已辨认的搬运量。"
     "只凭这一先后关系，尚无法判定推迟分配能避免其中多少搬运。") if attributed else "",
    ("表中一次四组对照对应一个种子，正常进程与观测进程分列。整波搬运量的变化只给出策略的系统级效应，"
     "辨认由提前分配导致的后续恢复还需下方的页身份、分配参数和实际搬运作业。"
     +link("reservation_interactions.csv","四组绝对测量、策略差值与限额生效观测")
     +(" · "+link("reservation_intervals.csv","分种子范围、均值及独立进程区间") if (t/"reservation_intervals.csv").exists() else "")
     +(" · "+link("reservation_matched_sessions.csv.gz","相同会话的四个绝对 TCT 和交互项") if (t/"reservation_matched_sessions.csv.gz").exists() else "")) if len(quartets) else "",
    md(lease_rows,{"mode":"TTL 工况","gpu":"GPU 池 GiB","rep":"观测种子","B":"并发","N":"目标 token","ttl_granted_pages":"累计授予页次","ttl_deferred_granted_pages":"其中异步归还路径","ttl_forced_reclaim_pages":"提前收回页次","peak_MiB":"租约覆盖峰值 MiB","mean_MiB":"时间均值 MiB","active_pct":"有租约的波次时间 %"}) if len(lease_rows) else "",
    "从进程启动累计授予和归还事件，在每波首个 Agent 开始至末个 Agent 结束之间积分。一个租约覆盖一个 2 MiB GPU 页，页也可能被活跃请求引用。表中容量描述租约覆盖范围，额外占用需要比较这些页在原生策略下的实际引用和淘汰情况。" if len(lease_rows) else "",
    "WAITING_FOR_REMOTE_KVS 状态中的一个请求可能已经命中大量本地页。引用的逻辑页总量含驻留前缀及共享页。分配器中新取出的物理页通过 allocate_slots 动态范围内的 BlockPool.get_new_blocks 单独计数，初期只有逻辑页样本的波次保留空值。级联需要先验时序和干预两方面支持。增强观测将被淘汰页的哈希关联到后续外部 KV 命中，并记录当时的分配请求。每次淘汰使用最近 262,144 个条目的有限索引。",
    md(pressure[(pressure.N.isin([8192,16384,32768]))&(pressure.B.isin([32,64,128]))],{"mode":"策略","gpu":"标称池 GiB","B":"并发","N":"目标 token","r":"进程","ref":"引用峰值 GiB","new":"实测新取峰值 GiB","prem":"抢占数","peak":"引擎批次峰值"}),
    fig("workingset","64×16K 波次的 GPU 引用量、CPU 已占空间和其中可淘汰部分，按 100 ms 取样。"),link("pressure.csv.gz","逐批状态和分配计数")+" · "+link("pools.csv.gz","各波工作集时序"),
    md(revisits.groupby(["mode","gpu","B","N"],as_index=False).agg(trials=("run","nunique"),lookups=("rid","size"),pages=("tested","sum"),known=("eviction_owner_known","sum"),flag=("evicted_after_async_lookup","sum"),covered=("call_checked_pages","sum"),direct=("async_alloc_evictions",lambda s:s.sum(min_count=1)),held=("evicted_with_remote","sum")) if len(revisits) else revisits,{"mode":"策略","gpu":"池 GiB","B":"并发","N":"材料 token","trials":"观测进程","lookups":"查询次数","pages":"查验页次数","known":"已知淘汰方","flag":"分配方上次查询标记为异步","covered":"新钩子查验页次","direct":"本次异步恢复分配淘汰","held":"上个调度边界有等待页"}),
    "同一页可被重试多次。早期钩子记录了淘汰方请求上一次外部查询的异步标记。该请求恢复后的普通 Decode 分配也可能保留此标记，因此无法用它确认本次分配的用途。新钩子检查淘汰发生的 allocate_slots 调用是否同时设置 delay_cache_blocks 和正的 num_external_computed_tokens；缺少该证据的行留空。等待页数量取上个调度边界。",
    md(revisits[revisits.confirmed_job.notna()].groupby(["mode","gpu","B","N"],as_index=False).agg(jobs=("confirmed_job","size"),pages=("tested","sum"),covered=("call_checked_pages","sum"),checked_jobs=("affected_job","count"),affected=("affected_job",lambda s:s.sum(min_count=1)),direct=("async_alloc_evictions",lambda s:s.sum(min_count=1)),cross=("other_session_async_alloc_evictions",lambda s:s.sum(min_count=1))) if "confirmed_job" in revisits else pd.DataFrame(),{"mode":"策略","gpu":"池 GiB","B":"并发","N":"材料 token","jobs":"一对一匹配的实际恢复作业","pages":"对应加载页次","covered":"新钩子查验页次","checked_jobs":"新钩子覆盖作业","affected":"含异步分配淘汰页的作业","direct":"有异步分配淘汰证据的页次","cross":"其中可确认来自其他会话"}),
    ("一对一关联要求同一 Agent 请求只有一次正外部查询和一个 H2D 作业，查询覆盖完整 token 页，提交和完成查询的字节均与页数一致。此处只核实观测到的先后关系，能否通过减少提前占位来消除搬运，仍需匹配的干预对照。"+link("revisits.csv.gz","查询、淘汰来源与恢复作业")) if len(revisits) else "",
    md(w[w.byte_gate_checks.notna()],{"mode":"策略","rep":"进程编号","B":"并发","N":"材料 token","byte_gate_checks":"判断次数","byte_gate_deferrals":"推迟次数","max_new_GiB":"新页峰值 GiB","preemptions":"抢占","load_GiB":"H2D GiB","store_GiB":"D2H GiB"}) if w.byte_gate_checks.notna().any() else "",
    md(agents[agents.observer==0].groupby(["mode","gpu","cpu","B","N"],as_index=False).agg(n=("rep","nunique"),pairs=("exact_sessions","sum"),all=("total","sum"),d2h=("store_delta_GiB","median"),tct=("matched_tct_delta_ms","median"),slo=("goodput_delta","median")) if len(agents) else agents,{"mode":"干预","gpu":"标称 GPU GiB","cpu":"CPU GiB","B":"并发","N":"材料 token","n":"进程","pairs":"相同完整会话","all":"会话","d2h":"写回变化 GiB","tct":"匹配 TCT 变化 ms","slo":"整波 SLO goodput 变化／秒"}) if len(agents) else "",
    ("闭环策略对照按任务编号、负载和观测状态配对。TCT 差只取每个请求的输入输出摘要均相同的会话，再逐进程取中位。整波流量和 goodput 保留所有会话。自动容量使用 48 GiB 显式池作为参照。"+link("agent_pairs.csv","逐进程策略配对及分母")) if len(agents) else "")
early=stages.dropna(subset=["early_hi","notice"]).copy() if len(stages) else stages
route_summary=pd.DataFrame()
split_summary=pd.DataFrame()
resident_check=""
fixed_cost=pd.DataFrame()
if len(fixed_pairs):
    selected_fixed=fixed_pairs[(fixed_pairs.observer.eq(0)&fixed_pairs.input_output_match&fixed_pairs.counters_match) |
                               (fixed_pairs.observer.eq(1)&fixed_pairs.strict)]
    per_process=selected_fixed.groupby(["B","L","observer","rep","run"],as_index=False).agg(
        trials=("trial","size"),ttft=("donor_ttft_delta_ms","median"),wall=("wave_delta_ms","median"))
    fixed_cost=per_process.groupby(["B","L","observer"],as_index=False).agg(
        processes=("rep","nunique"),trials=("trials","sum"),low=("ttft","min"),high=("ttft","max"),
        wall_low=("wall","min"),wall_high=("wall","max"))
if len(forward_pairs) and "restore_resident_verified" in forward_pairs:
    verified=forward_pairs[forward_pairs.restore_resident_verified.eq(True)]
    resident_check=(f"在 {verified.run.nunique()} 个独立观测进程的 {len(verified)} 个恢复与驻留配对中，每位恢复方均按目标字节完成 H2D，驻留方每个前缀的完整页均在 GPU 命中，"
                    f"驻留试验的 H2D 计数增量为零，其他请求的前缀命中、所有输出以及 worker 成员覆盖也通过核对。"
                    f"其中 {int(verified.forwards.eq(verified.ref_forwards).sum())} 对的 forward 总次数相同。逐批比对时，{int(verified.same_geometry.eq(False).sum())} 对的实际形状序列有差异，"
                    f"{int(verified.same_ordered_members.eq(False).sum())} 对的请求槽位序列有差异。只有完整工作量也匹配，才能据此讨论固定批次的端到端差值。")
if len(separations):
    split_summary=separations.groupby(["rep","observer"],as_index=False).agg(steps=("step","size"),
        empty=("sent",lambda x:x.eq(0).sum()),admitted=("sent","sum"),other=("unexpected","sum"),
        seen=("worker_seen","sum"),isolated=("worker_isolated",lambda x:x.eq(True).sum()))
    split_summary.loc[split_summary.observer.eq(0),["seen","isolated"]]=np.nan
if len(routes):
    measured_routes=routes[routes.arm.eq("restore") & routes["mode"].isin(["native","budget","budget64","budget1024","adaptive","early","splitready"])].copy()
    measured_routes["confirmed_bytes"]=measured_routes.submitted_bytes.where(measured_routes.arm_reconciled)
    measured_routes["confirmed_sync"]=measured_routes.sync_bytes.where(measured_routes.arm_reconciled)
    route_summary=measured_routes.groupby(["mode","gpu","cpu","role"],as_index=False).agg(
        requests=("rid","size"),audited=("arm_reconciled","sum"),full=("full_request",lambda x:x.eq(True).sum()),
        total=("confirmed_bytes",lambda x:x.sum(min_count=1)/2**30),sync=("confirmed_sync",lambda x:x.sum(min_count=1)/2**30))
if len(early):
    early["probe_to_notice"]=(early.notice-early.early_hi)/1e6
    early["probe_width"]=(early.early_hi-early.early_lo)/1e6
    early["notice_to_admit"]=(early.admission-early.notice)/1e6
section("8　恢复准入、拆批和逐层消费",
    "恢复请求有两个起点。HTTP TTFT 从请求发出计时，工具返回至首 token 还包含客户端或策略等待。客户端串行对照 split 等待全部前台请求结束才发出恢复请求。单独的 splitready 对照让已收成功回执的恢复请求在引擎中独占一个调度步，其他请求保留 KV，下一步恢复原生调度。对照保持前台输入、全部输出和 H2D 字节一致。前台类型由受控到达定义，实际混合情况由 model runner 的请求身份确认。",
    md(route_summary,{"mode":"策略","gpu":"GPU GiB","cpu":"CPU GiB","role":"恢复方","requests":"尝试请求","audited":"完成字节与服务计数均核对的请求","full":"其中足量恢复","total":"已核对 H2D GiB","sync":"其中同步路径 GiB"}) if len(route_summary) else "",
    ("表中只取前台与恢复并行的 restore 试验。长、短由每个请求输入的完整页数定义。按请求 ID 追踪每个 H2D 作业的搬运列表、成功完成状态及完成字节，再与同次试验的服务加载计数核对。同步或异步取自 worker 的实际作业元数据。一次试验可以既有同步短恢复又有异步长恢复。另表记录各请求目标字节、实际提交量及自适应策略的正命中判断次数。"+link("controlled_routes.csv","逐恢复请求的路径、字节与核对分母")) if len(routes) else "",
    md(forward_pairs[forward_pairs.complete & forward_pairs.same_outputs].groupby(["arm","ref"],as_index=False).agg(pairs=("run","size"),geometry=("same_geometry",lambda s:s.eq(True).sum()),members=("same_ordered_members",lambda s:s.eq(True).sum()),known=("matched_forward_sequence","count"),exact=("matched_forward_sequence",lambda s:s.eq(True).sum())) if len(forward_pairs) else forward_pairs,{"arm":"试验","ref":"对照","pairs":"完整覆盖且输出相同的试验对","geometry":"逐批几何相同","members":"逐批成员及顺序相同","known":"可判断完整序列","exact":"完整序列匹配"}),
    resident_check,
    md(fixed_cost,{"B":"请求数","L":"恢复前缀 token","observer":"引擎观测","processes":"独立进程","trials":"合格试验对",
        "low":"恢复方 TTFT 增量最小 ms","high":"最大 ms","wall_low":"整波增量最小 ms","wall_high":"最大 ms"}) if len(fixed_cost) else "",
    ("驻留参考的收益按同进程内恢复减驻留计算，先取试验对的差值中位，再给出种子间范围。"
     "正常进程要求输入、输出和 H2D 计数符合预期。引擎观测行还要求恢复及驻留页的来源、字节和整段实际 forward 工作量序列一致。"
     "这些增量包含恢复与就绪协调，给出该受控场景里维持驻留能省的时间。") if len(fixed_cost) else "",
    (md(fixed_pairs.groupby(["B","L","observer"],as_index=False).agg(n=("run","nunique"),pairs=("run","size"),
        verified=("counters_match","sum"),same=("strict","sum")),{"B":"总请求数","L":"恢复前缀 token","observer":"引擎观测","n":"独立进程","pairs":"驻留与恢复对","verified":"加载计数相符","same":"全部证据通过且物理批序列相同"})+
     "\n\n正常进程保存性能与加载计数。判断物理批序列相同使用独立观测进程。"+link("fixed_batch_pairs.csv","各对照的恢复方 TTFT、前台完成时间和整波时长差")) if len(fixed_pairs) else "另设原生 vLLM 的 1、2、8 请求对照。一次仅恢复一个请求，其他请求的前缀预先驻留。每个进程内随机排列驻留与恢复的运行次序，逐个 forward 核对槽位与工作量。",
    ("按真实 worker 的 forward 顺序比较请求槽位、有效及填充形状、prefill/decode 数和 Graph 模式。新观测还检查每槽本轮 token 数、已计算长度及 prefill 长度。较早记录中，两组只要已观测维度不同，就能排除相同序列；可见维度一致但缺少逐槽数据时标为未知。这里的完整序列匹配只覆盖这些工作量字段，地址映射及执行时刻仍可不同。正常进程的端到端差值保留闭环批次变化，固定单请求 forward 的驻留对照另见逐层试验。"+link("physical_forward_pairs.csv","各进程同批次条件的核对结果")) if len(forward_pairs) else "",
    md(join[(join.label=="restore_vs_split") & join["mode"].eq("native") & join.exact & join.byte_match & join.observer.eq(0)].groupby(["gpu","cpu","B"],as_index=False).agg(n=("rep","nunique"),long=("long_tool_to_first_delta_ms","median"),short=("short_tool_to_first_delta_ms","median"),peers=("peer_last_delta_ms","median")),{"gpu":"GPU GiB","cpu":"CPU GiB","B":"前台","n":"进程","long":"并行相对客户端串行，长恢复工具返回至首 token 差 ms","short":"短恢复同口径差 ms","peers":"前台最后完成差 ms"}) if len(join) else "",
    md(split_summary,{"rep":"重复","observer":"引擎观测","steps":"尝试独占的调度步","empty":"该步无请求发出","admitted":"已调度请求数","other":"其中非目标请求","seen":"worker 见到的首批成员数","isolated":"worker 证实独占的步数"}) if len(separations) else ("已归档的引擎独占对照没有记录到目标恢复请求的独占调度步。" if len(join) and join["mode"].eq("splitready").any() else "引擎独占对照已通过 CPU 调度合约检查，GPU 验证仍在队列中。"),
    ("物理执行批按 model runner 准备的输入计数。全体请求均覆盖、无额外请求且输出和恢复字节一致时，逐组报告执行批数、混批数、有效 token 和填充 token 的差值。若每批完整读取一次 32 层的 Q/K/V、输出投影与 MLP 的 BF16 权重，可按相差的批次数估算权重读取需求。实际 HBM 读取量受缓存和内核实现影响。"+link("join_model_batches.csv","各工况实际执行批")+ " · "+link("join_pairs.csv","吞吐、时延与权重读取模型")) if (t/"join_model_batches.csv").exists() else "",
    md(early.groupby(["mode","bg","arm"],as_index=False).agg(n=("job","size"),width=("probe_width","median"),notice=("probe_to_notice","median"),admit=("notice_to_admit","median")) if len(early) else early,{"mode":"策略","bg":"前台状态","arm":"请求组合","n":"独立探测 job","width":"完成时间探测区间宽度中位 ms","notice":"首次探测成功至通知中位 ms","admit":"通知至准入中位 ms"}) if len(early) else "",
    "独立线程轮询原生完成事件，额外记录前一次查询起点和首次成功查询终点。探测成功与原生通知可能交错，差值保留符号。通知提前的时间机会还受 GPU 批次边界及模型依赖约束。",
    md(shortcuts.groupby(["observer","arm","B"],as_index=False).agg(n=("job","size"),used=("applied","sum"),gain=("early_to_native_ms","median")) if len(shortcuts) else shortcuts,{"observer":"重型观测","arm":"请求组合","B":"前台并发","n":"已发出通知","used":"提前采用","gain":"早于原生回调的中位 ms"}) if len(shortcuts) else "",
    md(chains[chains.matched==True].groupby(["mode","cupti_bytes"],as_index=False).agg(n=("run","size"),overlap=("overlap_pct","median"),notice=("dma_to_notice_ms","median"),attention=("dma_to_attention_ms","median")) if len(chains) else chains,{"mode":"策略","cupti_bytes":"匹配字节","n":"观测任务","overlap":"与 kernel 重叠 %","notice":"末笔完成至 scheduler ms","attention":"末笔完成至批次 Attention ms"}),
    md(factorial[(factorial.exact==True)&(factorial.bytes_pass==True)&(factorial.observer==0)].groupby(["counter_protocol","arm","ref","B"],as_index=False).agg(n=("run","nunique"),tct=("peer_delta_ms","median"),itl=("peer_itl95_delta_ms","median")) if len(factorial) else factorial,{"counter_protocol":"计数器初始化协议","arm":"试验","ref":"对照","B":"前台并发","n":"进程","tct":"前台完成时间差 ms","itl":"前台 p95 ITL 差 ms"}) if len(factorial) else "",
    md(interactions[interactions.observer.eq(0)],{"counter_protocol":"计数器协议","cohort":"进程组","B":"前台请求","processes":"独立进程","tct_interaction_ms":"请求完成时间交互 ms","itl95_interaction_ms":"请求 p95 ITL 交互 ms","wave_interaction_ms":"前台整波交互 ms","wave_interaction_ms_low":"整波 95% 下界","wave_interaction_ms_high":"上界"}) if len(interactions) else "",
    ("在同一进程内，先测量加入两个已预热 KV 的请求时注入后台 DMA 的影响，再减去只有前台请求时同量 DMA 的影响。正常进程核对四组输出、原生加载计数、注入字节和目标提交时刻。引擎逐请求的 GPU 命中只能在观测进程核验。每个前台槽位与自身对照，负值表示前一条件下 DMA 对该指标的增量较小。结果包含实际提交相位和闭环批次的变化。各进程内先对槽位取中位，再对独立进程取均值。整波直接按最早前台到达至最后完成计算。同一协议取得至少三个独立种子后给出 95% t 区间。先导组采用种子 1、2、4；记录其结果后固定追加种子 5 至 11，补充组单列。"+link("join_dma_interactions.csv","四组交互项、配对校验与实际提交相位")) if len(interactions) else "",
    md(device_control,{"arm":"观测条件","B":"前台请求","device_match":"注入流字节核验","expected_bytes":"应注入 B","peer_full_gpu_hits":"证实完整 GPU 前缀的前台数","donor_full_gpu_hits":"证实完整 GPU 前缀的加入数","copy_union_ms":"注入 H2D 并集 ms","peer_intersection_ms":"与前台存活交集 ms","peer_kernel_intersection_ms":"同时有前台存活及 kernel 执行 ms"}) if len(device_control) else "",
    md(device_control[device_control.expected_bytes.gt(0)],{"arm":"注入条件","B":"前台请求","device_match":"主机提交区间与设备同时吻合","anchor_uncert_us":"跨时钟半宽 µs","device_order_match":"私有流活动顺序和字节吻合","marked_copy_ms":"设备 H2D 并集 ms","marked_copy_kernel_ms":"设备 H2D 与 kernel 重叠 ms","marked_overlap_pct":"占搬运活动 %"}) if len(device_control) else "",
    ("同一份 CUPTI 记录另按设备时钟复核。先定位全捕获中唯一且内容正确的 3,217 B 结束标记，在该流逐笔核对长、短 H2D 和标记的顺序、方向与精确字节。每笔活动须对应同一主机线程的唯一预期 API，整条流也须没有其他搬运。设备拷贝与 kernel 的交集无需映射到客户端时钟。跨时钟列另外要求在所有校准样本形成的保守包络内，API 与软件提交仍唯一匹配。两列分别保留。每个注入条目核对首尾字节。以上均为独立的重型诊断。"+link("counterfactual_device_windows.csv","逐窗口时钟误差、搬运字节和交集")) if len(device_control) else "",
    ("重型诊断在请求全部结束后向同一私有流提交一笔独立的 3,217 B 标记。根据其 CUDA API、关联 ID 和设备活动识别流，再核对两笔注入的提交范围、各笔字节、整流总量及数据内容。表中 H2D 只计注入，原生恢复条件在此列为零。前台存活与 GPU kernel 执行的交集描述同时活动，加入请求后窗口内也可包含其算子。"+link("counterfactual_device_parts.csv","每笔注入的设备相位、相关数和字节覆盖")) if len(device_control) and (t/"counterfactual_device_parts.csv").exists() else "",
    (f"反事实实验共形成 {len(factorial)} 对运行条件，其中 {int(factorial[['connector_h2d','ref_connector_h2d']].isna().any(axis=1).sum())} 对至少一侧缺少连接器加载计数。进入上表需同时核实两侧原生加载量、注入搬运量和输出。注入要求在最后一个前台请求结束前完成 CPU 提交，随后核对每个软件条目的两端。判定设备上实际执行重叠另用 CUPTI。原始表保留缺测及输出不一致的配对。"+link("factorial.csv","逐对搬运验收和请求差值")) if len(factorial) else "",
    md(join[(join.label=="mode_vs_native")&(join.exact==True)&(join.byte_match==True)&(join.observer==0)].groupby(["mode","B"],as_index=False).agg(n=("rep","nunique"),donor=("donor_long_ttft_delta_ms","median"),other=("peer_last_delta_ms","median")) if len(join) else join,{"mode":"策略","B":"前台并发","n":"匹配进程","donor":"长恢复方 TTFT 差 ms","other":"最后在线请求差 ms"}),
    ("在同一前台类型、长短尺寸及缓存容量下，软件策略需要与原生基线三个相同种子的输出及搬运字节全部匹配，才进入四目标前沿。目标为长、短恢复方 TTFT、最后一个前台请求的完成时间和前台请求 p95 ITL。逐种子配对差值取中位，另列配对均值的 95% t 区间。前沿仅表示实测中位数的支配关系。"+link("policy_frontier.csv","与全部已调软件策略的对照")) if len(frontier) else "",
    "另外使用真实模型前缀生成全部 32 层 BF16 KV，以原 model logits 校验逐层和分组消费。模型 forward 固定，暴露第一个可消费层和整次解码就绪时间；页主序布局包含转为可消费布局的成本。该组在 Transformers 路径运行，vLLM 的原生 Graph 服务单独作为端到端基线。",fig("layers","逐层和分组的真实单 token forward，对齐全部 logits 及 KV 内容。"))
section("9　CPU 工具、CUDA 控制路径和采样边界",
    "工具共置样本要求至少一半调用时间落入真实前台请求或长搬运事件窗口。表中先取进程内中位数，再跨进程取中位。工具调用的 wall time 与线程 CPU 时间之差也包含测量误差和阻塞。",
    md(triple.groupby(["direction","tool"],as_index=False).agg(r=("rep","nunique"),seen=("start","size"),active=("three_way_ms",lambda s:(s>0).sum()),wall=("observed_ms","sum"),overlap=("three_way_ms","sum")) if len(triple) else triple,{"direction":"后台方向","tool":"实际工具","r":"CUPTI 进程","seen":"窗口内调用数","active":"三者实际相交的调用","wall":"累计可见调用 ms","overlap":"其中工具／大拷贝／kernel 同时相交 ms"}) if len(triple) else "",
    ("三者相交按每次真实工具调用的 wall 区间、同尺寸后台 GPU memcpy 和模型窗口内 kernel 的并集求交。累计工具时间可跨并行 CPU 核重叠，线程实际在核运行的细分时刻未采样。"+link("host_cupti.csv.gz","独立诊断运行的三方交集")) if len(triple) else "",
    md(host[(host.tool.isin(["ast","compile","memory"]))&(host.series!="priority")].groupby(["condition","tool"],as_index=False).agg(n=("rep","nunique"),ops=("ops","sum"),wall=("wall_ms","median"),cpu=("cpu_ms","median"),rate=("effective_GBs","median")) if len(host) else host,{"condition":"共置工况","tool":"工具","n":"进程","ops":"操作数","wall":"中位 wall ms","cpu":"中位 CPU ms","rate":"操作有效 GB/s"}),
    md(host_dma[host_dma.overlap>=.5].groupby(["dir","split"],as_index=False).agg(n=("rep","nunique"),samples=("run","size"),bw=("bw_delta_pct","median"),wall=("api_wall_delta_us","median"),cpu=("api_cpu_delta_us","median")) if len(host_dma) else host_dma,{"dir":"方向 0/1/2","split":"独立短提交线程","n":"进程","samples":"配对","bw":"长搬运带宽变化 %","wall":"API wall 差 µs","cpu":"API CPU 差 µs"}),
    "工具包括文件读取、AST、语法编译、CPU 哈希和 24 MiB 主机复制。分别记录单调时钟和线程 CPU 时间，内存复制字节按读加写记。推理独立、工具独立、工具与 DMA、工具与推理及三者共置采用不同工况；传输提交线程对照保留实际短任务发起延迟。这台机器的 perf_event_paranoid 为 4，可见 PMU 缺少主机内存控制器读写计数。工具搬移字节率和 CUDA API 时间可测，主机控制器饱和度、驱动内部锁归因及硬件 DMA 描述符数仍属未知。")
section("10　反事实和固定轨迹收益上界",
    "固定实际批次与稠密 BF16 模型。额外保留新算提示 token 的 Q/K/V、输出投影与三层 MLP 矩阵乘所需时间，以及同一批次顺序下每次完整 forward 的权重读取下界。按 800 TFLOP/s、2.1 TB/s 的宽松上限估计，并允许每批保留 256 MiB 权重，丢弃一个边界批次。两个下界与其他约束取最大值。权重读取模型假设装机路径按 BF16 原始字节取权重，改变批次、压缩权重或使用替代算法均会改变该参考值。[Hopper 架构说明](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) · [H100 PCIe 80 GB 规格](https://lenovopress.lenovo.com/lp1732-thinksystem-nvidia-h100-pcie-gen5-gpu)",
    "Oracle-1 固定原始请求、工具依赖与服务顺序，允许删除提交至 worker 获取完成的宽区间及请求自身恢复至后续准入的并集。窗内可并行执行的工作仅受上述计算与访存下界约束。Oracle-2 为完全落在波次内的 H2D、D2H 分别保留带宽约束，其余约束取最大值。每个方向取本机隔离长传输中最高的重复中位带宽；对应方向样本尚未取得时采用同机历史参考 52 GB/s。"+(f"本次重建采用 H2D {fmt(ora.oracle2_h_GBs.max())}、D2H {fmt(ora.oracle2_d_GBs.max())} GB/s。" if len(ora) else "")+"双向完全重叠、整个波次任意仲裁属于模型假设。",
    md(ora[(ora["mode"]=="native")&(ora.gpu==48)].groupby(["B","N"],as_index=False).agg(n=("rep","nunique"),wall=("wall_s","median"),o1=("O1_saving_s","median"),o2=("O2_saving_s","median"),own=("own_exposure_sum_s","median")) if len(ora) else ora,{"B":"并发","N":"目标 token","n":"进程","wall":"实测整波 s","o1":"Oracle-1 最多可省 s","o2":"Oracle-2 最多可省 s","own":"会话自身恢复等待之和 s"}),
    "Oracle-3 对记录了完整页身份的工况使用未来访问信息，模拟单位页最优替换，并报告 GPU 命中、GPU 加 CPU 可命中以及必须重新生成的页。以相同请求顺序的 LRU 为参照。此模型放宽任意页可重用、活跃请求占位和预取约束。它给出消除不必要恢复后仍可选择加载或重算的页数和条件性 PCIe 时间，不把多个差值相加。",
    "前缀可用性另外按真实请求的引擎到达时刻回放。只有成功且返回最终 token 用量的请求才能向模拟缓存发布完整提示页，失败请求仍计入查询分母。对同一批发布方，分别假设整条提示在请求到达或响应结束时可用。每次请求先查询，再更新缓存；同一时刻先查询。有限缓存按发布顺序刷新最近使用的页，GPU 与 CPU 的合计容量按唯一页计。只要遇到第一个缺页，后续命中都不能继续延长前缀。下表汇总页引用次数，一页被多次请求可重复计数。两种发布时间改变淘汰顺序，有限容量下的结果没有固定大小关系。" if len(prefix) else "",
    md(prefix_table,{"mode":"采集策略","B":"并发","gpu_gib":"GPU GiB","cpu_gib":"CPU GiB","publication":"模拟发布时间","lookup_clock":"查询取样点","runs":"波次进程","requests":"可见查询","publishers":"其中有最终用量","pages":"提示页次","unlimited":"无限容量前缀页次","combined":"有限容量前缀页次","stranded":"缺口后命中页次","cpu":"可用前缀中须由 CPU 提供的页次"}) if len(prefix_table) else "",
    prefix_observation,
    "LATS 的页边界另与真实工作流核对。下表只计扩充参考材料后、收到最终用量、提示长度恰为页大小倍数且首次 GPU 命中止于末页之前的请求。确认一次 2 MiB 加载要求同一请求的连接器命中 16 token、仅有一个 H2D 作业、提交字节与 worker 完成字节一致。"+link("tail_boundary.csv.gz","所有对齐提示的请求、加载作业和完成字节") if len(tail) else "",
    md(tail_counts,{"mode":"策略","gpu":"GPU GiB","cpu":"CPU GiB","prompt":"实际提示 token","processes":"观测进程","eligible":"满足边界条件","external":"外部命中末页","loaded":"确认加载 2 MiB","checked":"新探针关联到首次查询"}) if len(tail_counts) else "",
    "定向消融在上述末页条件下把原生外部查询的可加载 token 上限设为零，在 GPU 重算尾部。其余查询沿用原预算。参照与干预使用相同的原生连接器、布局、客户端代理和候选条件探针。调用数、闭环任务通过率、前台时延和输出一致性需分别检验。" if len(tail_counts) else "",
    tail_evidence,
    md(tail_pairs[tail_pairs.observer.eq(0)],{"rep":"正常进程种子","delta_load":"整波 H2D 差 GiB","matched":"完整输入输出相同会话","sessions":"全部会话",
        "delta_tct_s":"匹配会话 TCT 差中位 s","passed":"重算末页时答对","ref_passed":"默认策略答对"}) if len(tail_pairs) else "",
    ("表中取重算策略减默认策略。干预可改变并行采样、批次和后续缓存命中，将单页字节直接乘以查询数只能描述局部流量。"
     "是否改善系统性能，需结合正常进程的整波流量、任务正确率和配对时延判断。"
     +link("protocol_pairs.csv","末页策略与相同配置、代码和波序的参照")) if len(tail_pairs) else "",
    "加载模型先只计页字节数除以隔离长传输带宽。假定重算能够立即启动，重算预测成本减去理想加载成本，即为使两条路径追平所需的额外加载开销。按每次请求的反事实 CPU 页数分档，给出请求分布。启动、排队和准入中的哪些时间真正位于关键路径，需用实测轨迹核对。" if len(cost_sizes) else "",
    md(cost_sizes,{"payload":"模拟恢复量 MiB","n":"有校准的请求","runs":"轨迹进程","dma":"加载中位 ms","compute":"重算中位 ms","extra":"追平开销中位 ms","low":"请求 p5 ms","high":"请求 p95 ms"}) if len(cost_sizes) else "",
    ("逐请求表另列有首 token 时间时按该时刻发布、缺少时分别采用到达或响应结束的两种回放。到达时查询的四种回放使用相同的发布方和查询顺序。另固定响应结束发布，在引擎首次 GPU 前缀查询结束时重新取样；缺少该观测的请求不进入这一栏，合格发布方仍照常更新缓存。固定实测请求轨迹、一次性发布完整提示页、忽略生成页和运行中请求的显存占用，所得页数用于检验 Oracle 的假设。它们不直接给出线上 H2D 字节或闭环加速。"+link("oracle_prefix_replay.csv.gz","逐请求发布时间、前缀缺口与 CPU 页需求")) if len(prefix) else "",
    md(cache.groupby(["mode","gpu"],as_index=False).agg(waves=("run","size"),pages=("page_references","sum"),unique=("unique","sum"),external=("external_opportunities","sum"),load_s=("pci_seconds_if_all_loaded","sum")) if len(cache) else cache,{"mode":"策略","gpu":"池 GiB","waves":"轨迹","pages":"页引用","unique":"各波唯一页之和","external":"CPU 可补页","load_s":"若全加载，PCIe s"}),
    ("每个请求的 CPU 可补页可以按实测 PCIe 速率加载，也可以用 GPU-only 冷热前缀的首 token 时间差估计重算。每次只运行一个请求。冷、热两次分别核对 GPU 查询 token 增量，冷请求命中为零、热请求命中全部完整页，且两次输出 token 相同。按布局、长度和独立种子汇总正常进程，先取进程内中位数。每个曲线节点至少包含三个独立种子。早期只有复位与输出记录的样本单列保存。模型放宽前缀连续性，将孤立请求的冷暖 TTFT 差用作增量重算成本的近似；原请求已有前缀长度、批次和计算排队都可能改变该成本。并发请求的毫秒数不能直接相加为整波收益。"+cost_summary+link("oracle_decisions.csv.gz","逐请求缓存与重算参考")+(" · "+link("recompute_calibration.csv","逐试验查询、命中与输出核验") if (t/"recompute_calibration.csv").exists() else "")+(" · "+link("recompute_curve_points.csv","各布局和长度的种子数及计时范围") if (t/"recompute_curve_points.csv").exists() else "")) if len(decisions) else "")
extra=root/"DISCUSSION.md"
if extra.exists():sections.append(extra.read_text(encoding="utf8").strip())
if coverage.get("groups"):
    names={"core":"原始工作流扩容","hardware":"搬运、模型算子与前台对照","source":"源码 Agent 和交叉验证","controls":"缓存及恢复策略","ablations":"原生机制和补丁消融","cascade":"淘汰与末页重算、固定批次、关键回传和反事实复核"}
    progress=pd.DataFrame([{"family":names.get(k,k),**v} for k,v in coverage["groups"].items()])
    gate_path=root/"raw/gate.jsonl"
    gates=[json.loads(line) for line in gate_path.read_text().splitlines()] if gate_path.is_file() else []
    stops=sorted(e["unix"] for e in gates if e.get("phase")=="interrupted" and e["foreign_count"]>0)
    gated=[]
    retry_path=root/"raw/relay-failures.json"
    disconnects=pd.DataFrame(json.loads(retry_path.read_text())) if retry_path.is_file() else pd.DataFrame()
    retry_rows=[]
    if len(disconnects):
        replays={}
        for path in (root/"raw/unpacked").glob("*/config.json"):
            origin=json.loads(path.read_text()).get("process_options",{}).get("replay_from")
            if origin:replays.setdefault(str(origin),[]).append(path.parent)
        for (attempt,mode,rep,observer,wave),rows in disconnects.groupby(["attempt","mode","rep","observer","wave"]):
            complete_replay=any((d/wave/"before.json").is_file() and (d/wave/"after.json").is_file() for d in replays.get(str(attempt),[]))
            retry_rows.append(dict(mode=mode,rep=rep,observer=observer,wave=wave,slots=", ".join(sorted(rows.slot.unique())),
                                   errors=rows.upstream_disconnect_errors.max(),replay=complete_replay))
    for failure in sorted((root/"raw/unpacked").glob("*/failure.json")):
        if "foreign gpu process" not in failure.read_text().lower():continue
        archive=json.loads((failure.parent/".condition.json").read_text())
        start=int(archive["stamp"])/1e9
        stop=next((stamp for stamp in stops if stamp>=start),None)
        next_check=next((e for e in gates if stop is not None and e["unix"]>stop and e["phase"]=="before"),None)
        attempted=list(failure.parent.glob("wave-*"))
        completed=sum((w/"before.json").is_file() and (w/"after.json").is_file() for w in attempted)
        stamp=datetime.fromtimestamp(stop,timezone(timedelta(hours=8))).strftime("%m-%d %H:%M:%S") if stop else None
        file=archive["label"]+"_"+archive["stamp"]+".tar.gz"
        gated.append(dict(trial="["+archive["label"].split("-o")[0]+"](raw/archives/"+file+")",stop=stamp,
                    accepted=completed,partial=len(attempted)-completed,
                    recheck=(next_check["unix"]-stop)/60 if next_check else None))
    section("实验覆盖与失败记录",
        md(progress,{"family":"运行组","waves_accepted":"已完成服务波次","waves_planned":"计划服务波次","standalone_accepted":"已完成独立微基准","standalone_planned":"计划独立微基准"}),
        md(pd.DataFrame(retry_rows),{"mode":"服务工况","rep":"种子","observer":"引擎观测","wave":"缺结束计数的波次","slots":"收到 HTTP 500 的客户端","errors":"进程代理上游断连异常数","replay":"已取得显式关联的完整补测波次"}) if retry_rows else "",
        "这些失败尝试同时具有上游断连异常和客户端 HTTP 500。断连按服务进程计数，状态码按客户端记录，两者无法凭日志逐请求配对。同配置补测缩短代理空闲连接复用时间，每次从闭环工作流入口运行。干预效果另与代理配置一致的原生进程比较。[客户端退出、状态码与原始文件摘要](raw/relay-failures.json)" if retry_rows else "",
        md(pd.DataFrame(gated),{"trial":"因共享卡占用中断的工况","stop":"检测时间（上海）","accepted":"此前完整波次","partial":"未完成波次","recheck":"至下次已记录门禁检查 min"}) if gated else "",
        "遇到其他计算进程时，队列停止自己的服务，保留中断尝试，并在半小时后重新检查。未完成波次保留原始记录。复查间隔为空表示截至该快照尚无下一条检查记录。" if gated else "",
        ("同一实验配置、种子、波次顺序和观测方式因中断而重跑时，全部尝试均保留。同一协议的同一波次只进入汇总一次。选择顺序为正常结束的服务进程优先，其次按启动时间取最早有完整起止计数的波次。选择仅用完成状态和时间。"+link("wave_attempts.csv","逐次尝试、完整性与计入汇总的副本")) if gated else "",
        "同一配置和种子可供多个组复用，各行不可相加作为独立实验总数。服务波次要求同时有前后计数快照，独立程序要求通过自身正确性检查并退出。初期端口配置、派发参数错误以及客户端超时均保留原始尝试。[逐次失败摘要](raw/failures.json)")
section("复查与数据入口","[复现步骤](REPRODUCE.md) · [逐档校验清单](raw/catalog.json) · [共享卡门禁](raw/gate.jsonl) · [失败运行](raw/failures.json) · [历史固定报告](https://github.com/adamsir32/llm-inference-stall-characterization/blob/6c06d1b4c35b18f77509528a91233b362cfd02f5/lifecycle/REPORT.md)")
doc="\n\n".join(intro+sections).strip()+"\n"
(root/"REPORT.md").write_text(doc,encoding="utf8")
htmltext=mistune.create_markdown(plugins=["table"])(doc)
def embed(m):
    p=root/m[1];return 'src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'"'
htmltext=re.sub(r'src="(figures/[^"]+)"',embed,htmltext)
style="body{margin:0;background:#f7f8f7;color:#182629;font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif}main{max-width:1120px;margin:auto;padding:3rem 4vw 6rem}h1{font-size:2.35rem;line-height:1.18}h2{margin-top:2.6rem;color:#145268}table{border-collapse:collapse;display:block;overflow:auto;font-size:.88rem}td,th{padding:.42rem .7rem;border-bottom:1px solid #cfdbda;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#e7efef}img{display:block;max-width:100%;height:auto;margin:1.4rem auto}a{color:#086084}code{overflow-wrap:anywhere}@media print{body{background:white}main{padding:0}img{break-inside:avoid}}"
(root/"index.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>高并发长上下文 Agent 数据搬运</title><style>'+style+'</style><main>'+htmltext+'</main></html>',encoding="utf8")
