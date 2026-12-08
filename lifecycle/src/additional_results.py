"""Summarize layout controls, staggered arrivals, actual batch mix and independent traces."""
from collections import defaultdict
import csv,gzip,json
from pathlib import Path
from statistics import median
root=Path(__file__).resolve().parents[1];raw=root/"raw";tables=root/"tables"
def read(p):
    if not p.exists():return []
    with (gzip.open if p.suffix==".gz" else open)(p,"rt",encoding="utf8") as f:return list(csv.DictReader(f))
def emit(name,rows):
    if rows:
        with (tables/name).open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def group(rows,keys):
    d=defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys)].append(r)
    return d
def fmt(x):return "—" if x is None else f"{x:.2f}"
def med(v,k):return median(float(x[k]) for x in v if x.get(k) not in (None,""))
def tab(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","|"+"|".join(["---"]*len(head))+"|",*["| "+" | ".join(map(str,r))+" |" for r in rows]])
sections=[]
prof=read(tables/"profiler_perturbation.csv");windows=read(tables/"nsys_windows.csv")
if prof:
    perturb=[]
    for (family,metric),v in sorted(group(prof,["family","metric"]).items()):
        factors=[float(r["profiled"])/float(r["plain"]) for r in v]
        perturb.append([family,metric,len(v),fmt(median(factors)),fmt(min(factors)),fmt(max(factors))])
    sections.append("### Nsight Systems 的测时扰动\n\n"+tab(["对象","指标","同条件配对","profiled/plain 中位","最小","最大"],perturb)+
        "\n\n聚焦测量沿用同一随机顺序、Graph 长度、输入和输出校验。次数是同一对进程内的工况数。重型采集的时长不纳入正常性能曲线。[逐条件配对](tables/profiler_perturbation.csv)")
if windows:
    data=[]
    for kib in (4,32,128,2048):
        for mode in (0,1,2):
            v=[r for r in windows if r["family"]=="dma" and r["range"].startswith(f"kv-dma/{kib}/{mode}/") and not r["range"].endswith("/-1")]
            if not v:continue
            observed=[r for r in v if int(r["memcpy_bytes"])==32*2**20]
            data.append([kib,("逐块","批量","Graph")[mode],f"{len(observed)}/{len(v)}",
                fmt(med(observed,"memcpy_records")) if observed else "—",fmt(med(observed,"memcpy_union_ns")/1e6) if observed else "—",
                fmt(med(observed,"memcpy_gaps_ns")/1e6) if observed else "—",fmt(100*med(observed,"copy_window_fraction")) if observed else "—"])
    sections.append("### 固定净荷的物理搬运活动和空隙\n\n"+tab(["片段 KiB","发射路径","32 MiB 字节匹配","activity 数","活动并集 ms","首末搬运间空隙 ms","活动/标注窗口 %"],data)+
        "\n\n字节数不匹配的窗口以缺测标记。旧版 Nsight 对部分批量 API 缺少 memcpy activity；该行仍有独立的设备 Event、全量字节校验和无 profiler 带宽。活动占比表示可见时间覆盖率，硬件描述符和 Copy Engine 内部队列长度未知。[窗口表](tables/nsys_windows.csv)")
samples=read(tables/"sampled_gpu_metrics.csv")
if samples:
    display=[]
    for op in ("prefill_qkv","decode_qkv","decode_sdpa","kv_update"):
        for mode in ("alone","h2d","h2d_sm114"):
            v=[r for r in samples if r["family"]=="operators" and r["range"].startswith(f"kv-op/{op}/{mode}/") and r["range"].endswith("/0")]
            if not v:continue
            def sample(name):
                selected=[r for r in v if r["metric"]==name]
                return fmt(med(selected,"median")) if selected else "—"
            display.append([op,mode,min(int(r["samples"]) for r in v),*[sample(name) for name in ("SM Active [Throughput %]","DRAM Read Bandwidth [Throughput %]","DRAM Write Bandwidth [Throughput %]","PCIe RX Throughput [Throughput %]")]])
    if display:sections.append("### 实际并行区间的设备级硬件采样\n\n"+tab(["算子","搬运模式","单窗口最少样本","SM active %","DRAM read %","DRAM write %","PCIe RX %"],display)+
        "\n\n数据来自标注窗口内模型 kernel 与搬运确实重叠的采样点；独立条件取模型活动区间。数值使用工具提供的吞吐百分比。少量采样点难以代表短 kernel 的稳态，无法按单个算子精确拆分共享流量。[已暴露的指标与样本数](tables/sampled_gpu_metrics.csv)")
    if display and not any("L2" in r["metric"] for r in samples if r["family"]=="operators"):
        sections.append("本次并行采样的硬件指标集没有 L2 事务计数。L2 的直接读数限于历史独立算子重放，因此未给出共置损失中归属于 L2 的百分比。")
canonical={}
for pat in ("canonical-8G-r*","native-8G-r*"):
    for p in raw.glob(pat+"/*/controlled.jsonl"):
        if not (p.parent/"done.json").exists():continue
        mode=p.parent.parent.name.split("-")[0]
        observe=p.parent.parent.name.rsplit("obs",1)[1]
        for r in map(json.loads,p.open()):
            if r["arm"]!="restore":continue
            key=(r["rep"],observe,r["B"],json.dumps(r["config"]),r.get("background","decode"))
            canonical.setdefault(key,{})[mode]=r
comparison=[]
for (rep,obs,B,cfg,bg),arms in canonical.items():
    if set(arms)!={"native","canonical"}:continue
    left,right=arms["native"],arms["canonical"]
    metric="vllm:kv_offload_load_bytes_total"
    exact=all(metric in w["before"] and metric in w["after"] and w["after"][metric]-w["before"][metric]==w["expected"] for w in arms.values())
    match=all(a["tokens"]==b["tokens"] for k in ("donors","peers") for a,b in zip(left[k],right[k]))
    def timing(w):
        return median((d["pub"][0][1]-d["arr"])/1e6 for d in w["donors"]),(max(r["end"] for r in w["peers"])-min(r["arr"] for r in w["peers"]))/1e6
    a,b=timing(left),timing(right)
    comparison.append(dict(rep=rep,observe=obs,B=B,config=cfg,background=bg,exact_bytes=exact,equal_all_outputs=match,
                           canonical_minus_direct_donor_TTFT_ms=b[0]-a[0],canonical_minus_direct_last_peer_ms=b[1]-a[1]))
emit("canonical_compare.csv",comparison)
if comparison:
    clean=[r for r in comparison if r["exact_bytes"] and r["equal_all_outputs"] and r["observe"]=="0"]
    sections.append(f"### 安装版本的 canonical CPU 布局\n\n原生 canonical 布局以相同任务、容量和观测模式对照默认直接布局。共 {len(comparison)} 对真实恢复波次，其中 {len(clean)} 对满足无引擎插桩、字节及全部输出一致。不同形状的绝对延迟分别列出。该路径还显式指定了装机版本所需的 mp executor，布局的独立因果份额无法从这组服务对照识别。[逐波次对照](tables/canonical_compare.csv)")
if (tables/"workflow_distributions.csv").exists():
    sections.append("按工作流和并发波次分组的表列出会话 TCT 的 p50、p95、p99、可观测流式 TTFT、任务通过数和进程级区间。恢复频率另以独立服务为单位给出各自分子、分母汇总及比例。三个进程使用双自由度 t 区间，独立重复不足时留空。任务编号会随重复轮换，区间也反映任务组合差异。[工作流分布](tables/workflow_distributions.csv) · [各独立服务的恢复率](tables/recovery_rate_by_restart.csv)")
prior=read(root.parent/"study/tables/counter_instances.csv")
prior=[r for r in prior if r["model"]=="llama" and r["unit"] in ("qkv","attention")]
if prior:
    stat=[]
    for (phase,unit),v in sorted(group(prior,["phase","unit"]).items()):
        stat.append([phase,unit,len(v),fmt(med(v,"duration_ns")/1000),fmt(med(v,"sm_active")),fmt(med(v,"l2_hit_pct")),fmt(med(v,"dram_GB_s"))])
    sections.append("### 历史 Llama 独立算子的计数器基线\n\n"+tab(["阶段","算子","独立样本","持续 µs","SM active %","L2 命中 %","DRAM GB/s"],stat)+
        "\n\n数据取自相同服务器上的独立 NCU 算子采样。Decode QKV 已消耗较高的 HBM 读写带宽；prefill 的 SM 活跃度和 L2 命中率更高。具体形状、kernel 符号和 DRAM 读写字节见原表。这组数值用于解释资源需求，不能代替共置时的原位计数。[独立计数器实例](../study/tables/counter_instances.csv)")
batch_by_run=group(read(tables/"physical_batches.csv.gz"),["run"])
classes=[]
for (tag,),batches in batch_by_run.items():
    path=raw/tag/"controlled.jsonl"
    if not path.exists():continue
    for w in map(json.loads,path.open()):
        if w.get("background") not in ("mixed","prefill","writer_8k") or not w["donors"]:continue
        donor=w["donors"][0];lo=donor["arr"];hi=donor["pub"][0][1]
        count={"prefill_only":0,"decode_only":0,"mixed":0}
        for b in batches:
            if not lo<=int(b["t"])<=hi:continue
            pre=int(b["prefill_tokens"]);dec=int(b["decode_tokens"])
            if pre or dec:count["mixed" if pre and dec else "prefill_only" if pre else "decode_only"]+=1
        classes.append(dict(run=tag,background=w["background"],case=w["key"],arm=w["arm"],**count))
emit("physical_composition.csv",classes)
if classes:
    sums=[]
    for (bg,arm),v in sorted(group(classes,["background","arm"]).items()):
        sums.append([bg,arm,len(v),*[sum(int(x[k]) for x in v) for k in ("prefill_only","decode_only","mixed")]])
    sections.append("### 到达背景与实际物理批次\n\n"+tab(["施加的背景","条件","波次","纯 prefill 批","纯 decode 批","混合批"],sums)+
        "\n\n计数窗口从受控 donor 到达到首 token 发布。一个波次可以观察多个批次；数据说明恢复路径上的工作组成，单批准入时刻不能代替设备执行时刻。[逐波次物理组成](tables/physical_composition.csv)")
layout=[]
for p in sorted(raw.glob("layout-r*/*/stdout.csv")):
    if not (p.parent/"done.json").exists():continue
    layout+=read(p)
summary=[]
for key,v in group(layout,["MiB","layer_major","d2h","batch"]).items():
    units=group(v,["rep"])
    row=dict(zip(("MiB","layer_major","d2h","batch"),key));row["processes"]=len(units)
    for metric in ("list_us","submit_us","wall_us","event_ms","entries","host_calls"):
        row[metric]=median(med(z,metric) for z in units.values())
    row["GBs"]=int(key[0])*2**20/row["wall_us"]/1000
    summary.append(row)
emit("layout_summary.csv",summary)
if summary:
    v=[r for r in summary if r["MiB"]=="1024" and r["d2h"]=="0"]
    sections.append("### 同一组逻辑页的层布局\n\n"+tab(["1 GiB H2D 布局","API","条目","主机调用","填表 µs","提交 µs","设备 Event ms","GB/s"],
        [["逐层 64 KiB" if r["layer_major"]=="1" else "跨层 2 MiB","批量" if r["batch"]=="1" else "逐块",int(r["entries"]),int(r["host_calls"]),fmt(r["list_us"]),fmt(r["submit_us"]),fmt(r["event_ms"]),fmt(r["GBs"])] for r in v])+
        "\n\n相同页置换下逐字节还原全部 KV 净荷。这里改变受控缓冲区布局；服务的原生 canonical CPU 选项与改变 GPU 跨层存储分别测量。[各方向对照](tables/layout_summary.csv)")
requests=read(tables/"controlled_request_effects.csv.gz")
stagger=[r for r in requests if "0.004" in r["config"] and r["role"]=="donors" and r["exact_bytes"]=="True" and r["equal_output"]=="True" and "obs0/" in r["run"]]
if stagger:
    vals=[]
    for (mode,index),v in sorted(group([dict(r,mode=r["run"].split("-")[0]) for r in stagger],["mode","index"]).items()):
        vals.append([mode,"1 GiB" if index=="0" else "128 MiB",len(v),fmt(med(v,"restored_arrival_offset")),fmt(med(v,"resident_ttft_ms")),
                fmt(med(v,"restored_ttft_ms")),fmt(med(v,"ttft_delta_ms"))])
    sections.append("### 长恢复后到达的短请求\n\n"+tab(["策略","请求","正确配对","实测到达相对释放 ms","驻留 TTFT ms","恢复 TTFT ms","配对 Δ ms"],vals)+
        "\n\n短请求的目标到达偏移为 4 ms。逐个 donor 核对输出和波次恢复增量。队列、批次边界与模型执行同时变化，TTFT 差值不等于 Copy Engine 排队时间。[逐请求对照](tables/controlled_request_effects.csv.gz)")
    short_alone={r["run"]:r for r in requests if r["role"]=="donors" and r["B"]=="8" and r["background"]=="decode" and json.loads(r["config"])==[[1024,0]] and r["exact_bytes"]=="True" and r["equal_output"]=="True"}
    effects=[]
    for short in stagger:
        if short["index"]!="1" or short["run"] not in short_alone:continue
        alone=short_alone[short["run"]]
        effects.append(dict(run=short["run"],policy=short["run"].split("-")[0],short_with_long_delta_ms=short["ttft_delta_ms"],
                      short_alone_delta_ms=alone["ttft_delta_ms"],increment_ms=float(short["ttft_delta_ms"])-float(alone["ttft_delta_ms"])))
    emit("short_under_long.csv",effects)
    if effects:
        sections.append("保持 8 条在线 decode，对同一服务另取单独到达的 128 MiB 恢复作对照。下表先在每种到达配置内扣除其 GPU 驻留 TTFT，再比较两者；长请求、到达相位和短提示的首个标识 token 一起改变。\n\n"+tab(["策略","进程","短恢复独立增量 ms","短恢复跟随长恢复增量 ms","差中差 ms"],[[p,len(v),fmt(med(v,"short_alone_delta_ms")),fmt(med(v,"short_with_long_delta_ms")),fmt(med(v,"increment_ms"))] for (p,),v in group(effects,["policy"]).items()])+"\n\n[逐进程差中差](tables/short_under_long.csv)")
pol=read(tables/"budget_policy_effects.csv.gz")
if pol:
    vals=[]
    for (B,config,bg),v in sorted(group(pol,["B","config","background"]).items()):
        clean=[r for r in v if r["matched_bytes"]=="True" and r["matched_all_output"]=="True"]
        if not clean:continue
        vals.append([B,config,bg,f"{len(clean)}/{len(v)}",*[fmt(med(clean,k+"_budget_minus_async")) for k in ("donor_ttft","last_peer_ms","wave_ms","throughput")]])
    sections.append("### 两种原生准入策略在同一恢复负载下的差异\n\n"+tab(["在线数","恢复配置","背景","全匹配/尝试","预算减异步 donor TTFT ms","最后 peer ms","整波 ms","token/s"],vals)+
        "\n\n两条臂都真实恢复 KV。各列为同编号独立进程的配对差值中位数。恢复方获益与在线方代价分别保留，未通过输出或字节检查的工况仍在原表中。[策略配对](tables/budget_policy_effects.csv.gz) · [恢复与驻留的进程级区间](tables/matched_service_deltas.csv)")
contexts=[r for r in read(tables/"live_requests.csv.gz") if "-ctx" in r["wave"] and r["prompt_tokens"]]
if contexts:
    rws=[]
    for (w,),v in sorted(group(contexts,["wave"]).items(),key=lambda p:int(p[0][0].split("-ctx")[-1])):
        lens=[int(r["prompt_tokens"]) for r in v]
        rws.append([w.split("-ctx")[-1],len(v),min(lens),fmt(median(lens)),max(lens),sum(int(r["restore_jobs"] or 0) for r in v)])
    sections.append("### 保留真实工具的长上下文扫描\n\n"+tab(["首请求目标 token","模型调用数","实际最短","实际中位","实际最长","H2D job"],rws)+
        "\n\n按会话槽位从冻结语料选取参考段落，首次请求校准后固定前缀，后续步骤保留真实工具结果和历史。原始提示已超过目标时保留原文。记录的是引擎实收长度，任务难度与自然短提示分别解释。")
traces=read(tables/"live_cupti.csv")
io=[r for r in read(tables/"directional_wave_bytes.csv.gz") if r["background"]=="writer_8k"]
if io:
    arms=[]
    for (arm,),v in sorted(group(io,["arm"]).items()):
        complete=[r for r in v if r["load_bytes"]!="" and r["store_bytes"]!=""]
        if complete:arms.append([arm,len(complete),fmt(med(complete,"load_bytes")/2**20),fmt(med(complete,"store_bytes")/2**20),
                                  sum(float(r["load_bytes"])>0 and float(r["store_bytes"])>0 for r in complete)])
    sections.append("### 8K 写回与 1 GiB 恢复在同一波次发生\n\n"+tab(["路径","观测波次","H2D 中位 MiB","D2H 中位 MiB","两个方向均非零的波次"],arms)+
        "\n\n从 writer 发布第 4 个 token 后，以 0、4、16 ms 偏移发起第二个请求。引擎累计计数覆盖整波；设备交集见下一表。额外的 CUPTI 窗口从目标 H2D job 启动，因此可能漏掉更早提交的写回。")
if traces:
    vals=[]
    for r in traces:
        active=int(r["copy_intervals_ns"]);span=int(r["last_h2d"])-int(r["first_h2d"])
        vals.append([r["run"].split("/")[0],r["byte_match"],int(r["matched_bytes"])//2**20,r["correlated_copy_calls"],r["copy_activities"],
                     fmt(active/1e6),fmt(int(r["matched_bytes"])/span),fmt(int(r["compute_overlap_ns"])*100/active),fmt(int(r["concurrent_d2h_ns"])/1e6)])
    sections.append("### 本轮设备端关联与双向搬运\n\n"+tab(["服务","字节匹配","MiB","复制 API","H2D activity","H2D 并集 ms","GB/s","计算重叠 %","同时 D2H ms"],vals)+
        "\n\n使用同进程 CUPTI correlation ID 关联。D2H 交集只统计捕获窗口中确实出现的设备时间，不代表整波接收和写回总量。计数器增量与物理同时执行分别查阅。[物理活动与到达、通知、消费](tables/live_cupti.csv) · [按方向的累计字节增量](tables/directional_wave_bytes.csv.gz)")
    if (root/"figures/live_restore_stages.png").exists():sections.append("![本轮共享服务中 1 GiB 恢复的端到端轨迹](figures/live_restore_stages.png)")
    stages=[]
    for r in traces:
        if not r.get("request_arrival_ns") or r["byte_match"]!="True":continue
        origin=int(r["request_arrival_ns"])
        keys=("tool_return_ns","api_return","first_h2d","last_h2d","poll_ns","worker_notice_ns","scheduler_notice_ns","batch_ns","attention_ns","first_token_ns")
        stages.append([r["run"].split("/")[0],*[fmt((int(r[k])-origin)/1e6) if r.get(k) else "—" for k in keys]])
    if stages:sections.append("下列时刻以同一请求的 HTTP 到达为 0 ms。驱动返回、设备搬运、主机通知和首 token 属于不同时间点；首个 Attention 指首次包含恢复请求的消费批次。\n\n"+tab(["服务","模拟工具返回","复制 API 返回","首 H2D","末 H2D","观察完成","worker 通知","scheduler 接收","批次准入","首 Attention","首 token"],stages))
chain=read(tables/"restore_stages.csv.gz")
if chain:sections.append(f"合计 {len(chain)} 条具备请求归属的恢复链。文件逐列保存工具返回、HTTP 和引擎到达、GPU/CPU 查询、GPU 分页、列表准备、提交、H2D 完成、通知、准入和首次消费批次的 Attention。缺少物理轨迹或非流式首 token 的字段留空。[完整阶段表](tables/restore_stages.csv.gz)")
doc=root/"REPORT.md";marker="<!-- additional-measurements -->"
body=doc.read_text(encoding="utf8").split(marker)[0].rstrip()
doc.write_text(body+"\n\n"+marker+"\n\n"+"\n\n".join(sections)+"\n",encoding="utf8")
print(len(sections),"control and profile sections")
