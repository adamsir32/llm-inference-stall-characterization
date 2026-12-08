"""Report conditional frequencies, attainable time envelopes and counterexamples."""
import csv
from collections import defaultdict
import gzip
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parents[1];tables=root/"tables"
def read(name):
    path=tables/name
    if not path.exists():return []
    with (gzip.open if name.endswith(".gz") else open)(path,"rt",encoding="utf8") as f:return list(csv.DictReader(f))
def group(rows,key):
    d=defaultdict(list)
    for r in rows:d[key(r)].append(r)
    return d
def n(rows,k):return sum(float(r[k]) for r in rows if r.get(k))
def form(x,d=2):return "—" if x is None else f"{x:.{d}f}"
def pct(x,y):return form(100*x/y if y else None,3)
def med(rows,k):
    vals=[float(r[k]) for r in rows if r.get(k)]
    return median(vals) if vals else None
def table(labels,rows):
    return "\n".join(["| "+" | ".join(labels)+" |","|"+"|".join(["---"]*len(labels))+"|",*["| "+" | ".join(map(str,r))+" |" for r in rows]])
text=[]
ex=read("agent_wave_exposure.csv");jobs=read("agent_restore_jobs.csv");frag=read("agent_fragment_sizes.csv")
if ex:
    lines=[]
    for cfg,v in sorted(group(ex,lambda r:r["setting"]).items(),key=lambda pair:int(pair[0].split("-")[1][:-1])):
        related=[r for r in jobs if r["setting"]==cfg and r["temporal_return"]=="True"]
        den=n(v,"total_session_ms");hits=int(n(v,"returns_loaded"));known=int(n(v,"observed"))
        lines.append([cfg,len({r["run"] for r in v}),f"{hits}/{known}",pct(hits,known),form(n(v,"return_H2D_bytes")/2**20,1),
            int(n(v,"gaps_within_5ms")),int(n(v,"consecutive_job_gaps")),form(max(float(x["max_tool_reachable_MiB"] or 0) for x in v),0),
            pct(n(v,"union_async_wait_ms"),den),pct(n(related,"prep_thread_ms")+n(related,"submit_thread_ms"),den)])
    text.append("## 真实工具返回的发生频率与可回收时间\n\n"+table(["GPU 池","独立服务","加载/有来源候选","比例 %","加载 MiB","≤5 ms 间隔","可比较间隔","等待工具时可达缓存峰值 MiB","所有异步加载等待/会话时间 %","返回加载填表及提交线程时间/会话时间 %"],lines)+
         "\n\n36 GiB 属于充足容量。8、2、1 GiB 人为限制池大小，1 GiB 还增加每次工具等待 100 ms。均未在波次中途强制复位。每个波次开始时清空前一波缓存。不同波次之间不计算突发间隔。合并分子分母得到暴露比例，不能当作每个 Agent 都能获得的加速。异步等待取每个会话内的区间并集，其中既有必要依赖，也有可调度的等待。主机列只计算成功关联到工具返回的真实加载，并可能与推理并行。被其他会话复用的 GPU 页保留一份，缓存可达量不是独占或固定锁页量。[会话波次](tables/agent_wave_exposure.csv) · [实时状态序列](tables/concurrency.csv.gz) · [可达页](tables/tool_cache.csv.gz)")
    returnjobs=[j for j in jobs if j["temporal_return"]=="True"]
    if returnjobs:
        reuse=[]
        for cfg,v in sorted(group(ex,lambda r:r["setting"]).items()):
            actual=[r for r in returnjobs if r["setting"]==cfg]
            reuse.append([cfg,int(n(v,"gpu_local_tokens_at_return")),int(n(v,"cpu_external_tokens_at_return")),
                          int(n(actual,"bytes")/131072),sum(r["worker_ok"]=="True" for r in actual)])
        text.append("### 工具返回后的 KV 来源与 token 数\n\n"+table(["条件","GPU 本地命中 token","连接器报出的外部 token","成功 H2D 搬回的 token 等价值","关联完成 job"],reuse)+
                    "\n\n每个候选请求的本地前缀和外部前缀取引擎报告的最大值。最后两列只使用实际提交、完成、关联到请求的 job。实际搬回量按该模型每 token 128 KiB 换算；页对齐、共享前缀和调度决策可能使它与最终消费的唯一 token 数有别。")
        rows=[]
        for cfg,v in sorted(group(returnjobs,lambda r:r["setting"]).items()):
            rows.append([cfg,len(v),form(med(v,"bytes")/2**20),form(med(v,"prep_ms"),3),form(med(v,"submit_ms"),3),form(med(v,"gpu_event_ms"),3),
                form(med(v,"poll_to_worker_ms"),3),form(med(v,"worker_to_scheduler_ms"),3),form(med(v,"scheduler_to_batch_ms"),3)])
        text.append("### 实际工具返回触发的加载\n\n"+table(["条件","job","中位 MiB","填表墙钟 ms","提交墙钟 ms","设备 Event ms","观察完成至 worker 通知 ms","worker 至 scheduler ms","scheduler 至准入 ms"],rows)+
              "\n\n各列独立取中位数。设备活动可能在提交返回之前开始。异步完成状态的可见时刻取决于 worker 轮询。表中 scheduler 时刻来自接收函数入口，批次时刻来自调度调用返回。[请求、字节数及逐段时间](tables/agent_restore_jobs.csv)")
    if frag:
        regs=sorted({int(r["fragment_B"]) for r in frag if r["temporal_return"]=="True"})
        d=read("dma_granularity.csv");pr=read("producer_device.csv");rows=[]
        for size in regs:
            entries=n([r for r in frag if int(r["fragment_B"])==size and r["temporal_return"]=="True"],"entries")
            def lookup(mode):return med([r for r in d if r["direction"]=="0" and r["layout"]=="1" and r["kib"]==str(size//1024) and r["mode"]==str(mode) and r["metric"]=="GBs"],"median")
            def host(metric):return med([r for r in pr if r["depth"]=="256" and r["kib"]==str(size//1024) and r["metric"]==metric],"median")
            rows.append([size//1024,int(entries),form(size*entries/2**20,1),form(lookup(0)),form(host("rate_times_bytes_GBs")),form(host("prequeued_GBs")),form(lookup(1)),form(lookup(4))])
        text.append("### 真实片段落在哪个工作区间\n\n"+table(["真实软件片段 KiB","条目数","实际 MiB","逐块在线 GB/s","主机速率×片段 GB/s","预入队设备 GB/s","批量 API GB/s","114 CTA 搬运 GB/s"],rows)+
        "\n\n受控实验固定总量，预入队对照的深度上限为 256 个条目。在线值、主机速率和设备执行来自独立测量。相近的在线和预入队吞吐、同时更高的主机生产能力，表明逐块路径的设备执行与粒度也能限制吞吐。异步重叠、计时口径和采样误差使公式适合用作瓶颈检验。真实服务用批量提交，细粒度单 API 的损失只构成替代路径的对照。[真实片段频数](tables/agent_fragment_sizes.csv) · [独立主机和设备对照](tables/producer_device.csv)")
obs=read("instrumentation.csv")
neighbors=read("natural_return_neighbors.csv")
if neighbors:
    shorter=sum(r["twofold_smaller"]=="True" for r in neighbors)
    outstanding=sum(r["next_submit_before_previous_polled"]=="True" for r in neighbors)
    text.append(f"同一真实波次内得到 {len(neighbors)} 对按提交时刻排序的相邻工具返回加载，其中 {shorter} 对后一个加载的字节数至多为前一个的一半，{outstanding} 对在前一加载被 worker 观察为完成之前提交。受控长短恢复的到达密度与真实频率分别解释。主机尚未轮询到完成不能直接证明设备仍在传输。[逐次相邻到达](tables/natural_return_neighbors.csv)")
if obs:
    vs=[float(r["delta_pct"]) for r in obs]
    text.append(f"### 插桩扰动\n\n同一配置、任务编号、工具等待和并发数下，按工作流分别对独立服务的会话 TCT 中位数配对。共 {len(vs)} 对，插桩相对变化的中位数为 {median(vs):+.2f}%，范围为 {min(vs):+.2f}% 到 {max(vs):+.2f}%。该范围也包含模型输出分支和系统波动。正常性能结论使用无引擎插桩配对。[各组扰动](tables/instrumentation.csv)")
gpu=read("offload_vs_gpu_only.csv")
if gpu:
    rows=[]
    for cap,v in group(gpu,lambda r:r["cap_GiB"]).items():
        matched=[r for r in v if r["equal_trajectory"]=="True"]
        rows.append([cap,len(v),len(matched),form(med(matched,"native_minus_gpu_only_ms"))])
    text.append("### 原生 CPU 卸载和 GPU-only 淘汰重算\n\n"+table(["GPU 池 GiB","相同任务和槽位","输入与输出轨迹均一致","原生减去 GPU-only 的 TCT 中位差 ms"],rows)+
        "\n\n逐会话核对请求体摘要与输出摘要的多重集合，允许并行分支改变发送次序。仅用轨迹一致的样本计算差值。服务对照同时包含写回、内存管理和批次变化。[所有配对及反例](tables/offload_vs_gpu_only.csv)")
ops=read("operator_interference.csv")
if ops:
    rows=[]
    for op,v in sorted(group(ops,lambda r:r["op"]).items()):
        def stat(mode,metric):return med([x for x in v if x["mode"]==mode and x["metric"]==metric],"median")
        rows.append([op,*[form(stat(m,"op_slowdown_pct"),1) for m in ("h2d","d2h","h2d_sm8","h2d_sm114")],
                         form(stat("h2d","copy_slowdown_pct"),1),form(stat("h2d","overlap_pct"),1),form(stat("h2d","delta_op_us"),2)])
    text.append("### 共置时算子和搬运双方的代价\n\n"+table(["算子","H2D Δ%","D2H Δ%","SM 8 CTA H2D Δ%","SM 114 CTA H2D Δ%","H2D 搬运自身 Δ%","算子与 H2D 重叠 %","每次算子 H2D Δ µs"],rows)+
        "\n\n同一权重、输入、输出及 Graph 配置，计算和 256 MiB 拷贝分别设单独运行对照。百分比须结合绝对微秒解读，极短 kernel 的百分比可很大。候选低干扰窗口需要同时检查算子代价、搬运进度和共享服务的尾延迟。旧 NCU 单独重放的 L2/HBM/SM 数值保留在历史表中。[全部方向、大小和区间](tables/operator_interference.csv) · [历史独立硬件计数](../study/tables/counter_instances.csv)")
    direct=[r for r in ops if r["metric"]=="op_slowdown_pct" and r["mode"]=="h2d"]
    eligible=[r for r in direct if med([z for z in ops if z["op"]==r["op"] and z["mode"]=="h2d" and z["metric"]=="overlap_pct"],"median")>=80]
    if eligible:
        best=min(eligible,key=lambda r:float(r["median"]))
        same=[r for r in ops if r["op"]==best["op"] and r["mode"]=="h2d"]
        cp=med([r for r in same if r["metric"]=="copy_slowdown_pct"],"median")
        us=med([r for r in same if r["metric"]=="delta_op_us"],"median")
        text.append(f"在连续 H2D 与算子活动重叠达到 80% 的条件中，受测算子相对减速最低的是 {best['op']}，中位 +{float(best['median']):.2f}%（每次 +{us:.2f} µs），复制方为 {cp:+.2f}%。这给出了安排搬运的候选窗口；部署价值取决于这种形状在真实执行流中的占比，以及等待该窗口是否推迟恢复请求。")
doc=root/"REPORT.md";marker="<!-- measured-interpretation -->"
data=doc.read_text(encoding="utf8").split(marker)[0].rstrip()
doc.write_text(data+"\n\n"+marker+"\n\n"+"\n\n".join(text)+"\n",encoding="utf8")
print(len(text),"conditional analyses")
