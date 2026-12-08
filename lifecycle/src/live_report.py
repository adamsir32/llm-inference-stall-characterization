"""Build measured-results sections from verified rows, including missing coverage."""
from collections import defaultdict
from pathlib import Path
import csv
import gzip
import json
from statistics import median

root=Path(__file__).resolve().parents[1];tables=root/"tables"
def read(name):
    f=tables/name
    if not f.exists():return []
    opener=gzip.open if f.suffix==".gz" else open
    with opener(f,"rt",encoding="utf8") as z:return list(csv.DictReader(z))
def group(rows,keys):
    d=defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys)].append(r)
    return d
def fmt(value,digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"
def val(v):
    return float(v) if v not in (None,"") else None
def med(rows,key):
    vs=[val(r[key]) for r in rows if val(r.get(key)) is not None];return median(vs) if vs else None
def tab(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","|"+"|".join(["---"]*len(head))+"|",*["| "+" | ".join(map(str,r))+" |" for r in rows]])
sections=[]
sessions=read("live_sessions.csv.gz");requests=read("live_requests.csv.gz")
if sessions:
    norm=[]
    for s in sessions:
        label=s["run"].split("/")[0]
        caps=label.split("-")
        setting="-".join(c for c in caps if not (c.startswith("r") and c[1:].isdigit()))
        norm.append(dict(s,setting=setting))
    counts=[]
    for (setting,wave),v in sorted(group(norm,["setting","wave"]).items()):
        known=sum(int(s["observed_returns"]) for s in v);hits=sum(int(s["returns_with_load"]) for s in v)
        candidate=sum(int(s["temporal_returns"]) for s in v)
        counts.append([setting,wave,len(v),sum(int(s["http_requests"]) for s in v),candidate,known,hits if known else "—",
                       fmt(100*hits/known,1)+"%" if known else "—",fmt(med(v,"tct_ms"))])
    sections.append("## 本轮真实 Agent 观测\n\n"+tab(["服务条件","并发波次","会话","模型请求","工具返回候选","有来源记录","发生加载","所占比例","会话 TCT 中位数 ms"],counts)+
        "\n\n每个会话独立运行历史工作流。表中模型请求为关联到客户端代理的物理调用。比例的分母限于可关联到引擎查找的候选请求。低容量配置和显式复位分别标识。工作流失败仍进入时长统计。")
    if (root/"figures/live_wave.png").exists():
        sections.append("![真实并发会话时间线及 KV 容量](figures/live_wave.png)\n\n容量曲线以 GiB 表示。GPU 按每页 2 MiB；CPU 用本次实际搬运字节数和 chunk 数核对换算因子。[逐时间点占用和容量](tables/pool_bytes.csv.gz)。底图按仍处于工具调用的会话，统计已释放、仍有有效缓存哈希且未观察到淘汰的去重 GPU 页。共享页只计一次；这表示可达的 cache 足迹，其中可能包括同时被其他请求使用的页。")
jobs=read("jobs.csv.gz")
if (root/"figures/live_restore_wave.png").exists():
    sections.append("![实际发生 CPU 恢复的并发波次](figures/live_restore_wave.png)\n\n红色区间表示观测到的异步加载至准入等待。第二行按实际物理批次显示每个 Agent 的 prefill 和 decode 准入时刻。同一形状的点并不代表相同 kernel 时长。")
if jobs:
    rows=[]
    for (direct,),v in group(jobs,["h2d"]).items():
        verified=[r for r in v if r["ok"]=="True"]
        rows.append(["H2D" if direct=="True" else "D2H",len(v),len(verified),fmt(sum(int(r["bytes"]) for r in verified)/2**30),
                     fmt(med(verified,"entries")),fmt(med(verified,"event_ms"))])
    sections.append("## 本轮原生连接器搬运\n\n"+tab(["方向","已提交 job","worker 确认成功","累计 GiB","中位软件条目数","中位 Event 区间 ms"],rows)+
        "\n\n累计量含预热和受控实验。单次 Event 覆盖该 stream 上开始与结束标记间的时间。API 调用数与硬件描述符数需独立证据。")
pairs=read("paired.csv.gz")
if pairs:
    coverage=sum(r["exact_restore"]=="True" for r in pairs)
    clean=[r for r in pairs if r["exact_restore"]=="True" and r["donor_output_match"]=="True" and r["peer_output_match"]=="True"]
    rows=[]
    for (B,config,background),v in sorted(group(clean,["B","config","background"]).items(),key=lambda x:(int(x[0][0]),x[0][1])):
        for prefix in ("native","budget"):
            w=[r for r in v if r["run"].startswith(prefix) and "-obs0" in r["run"]]
            if not w:continue
            rows.append([prefix,B,background,config,len(w),fmt(med(w,"donor_ttft_ms")),fmt(med(w,"median_peer_itl_ms")),
                        fmt(med(w,"max_peer_itl_ms")),fmt(med(w,"wave_ms")),fmt(med(w,"throughput"))])
    s=f"## 受控恢复与同批损益\n\n共 {len(pairs)} 对观测，{coverage} 对通过实际字节匹配，{len(clean)} 对还满足恢复方和所有在线方的输出摘要一致。以下仅取无引擎插桩的正确配对，正延迟表示恢复臂更慢。\n\n"
    if rows:s+=tab(["策略","在线请求","背景配置","恢复 token 数与延迟秒","配对","donor TTFT Δ ms","peer ITL 中位 Δ ms","peer 最大 ITL Δ ms","整波 Δ ms","输出 token/s Δ"],rows)
    sections.append(s)
dma=read("dma_granularity.csv");dev=read("producer_device.csv")
if dma:
    rows=[]
    for k in (4,8,16,32,64,128,256,512,1024,2048,4096):
        r=[x for x in dma if x["direction"]=="0" and x["layout"]=="1" and int(x["kib"])==k and x["metric"]=="GBs"]
        if r:rows.append([k,*[fmt(next((float(v["median"]) for v in r if v["mode"]==str(i)),None)) for i in range(5)]])
    sections.append("## 固定 32 MiB 的搬运粒度扫描\n\n"+tab(["片段 KiB","逐块 H2D GB/s","批量 API","预建 Graph","SM 8 CTA","SM 114 CTA"],rows)+
        "\n\n![双向与单向粒度扫描](figures/dma.png)\n\n数值来自目的页置换布置、逐字节校验通过的完整进程。分层表还提供顺序目的地、反向传输和双向总净荷的结果。Graph 实例化开销未纳入稳态。")
if dev:sections.append("![命令提交能力与预入队设备执行](figures/producer_device.png)\n\n在独立测量中先阻止设备取走工作，限制在途条目数，再测逐块提交速率。发生门控超时的数据排除。设备执行与在线吞吐用另一计时区间和另一组独立试验。")
if read("operator_interference.csv"):
    sections.append("## BF16 算子与搬运资源竞争\n\n![独立算子共置矩阵](figures/operators.png)\n\n每个进程先以同算子的无搬运中位数归一化，再跨进程汇总。需结合真实重叠比例和拷贝方相对单独搬运的减速解释。SDPA 探针的后端和输入布局与服务分页 Attention 分别记录。")
dest=root/"REPORT.md";text=dest.read_text(encoding="utf8");marker="<!-- live-measurements -->"
text=text.split(marker)[0].rstrip()
if sections:text+="\n\n"+marker+"\n\n"+"\n\n".join(sections)
dest.write_text(text+"\n",encoding="utf8")
print(len(sections),"live sections",len(sessions),"sessions")
