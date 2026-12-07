"""Recompute the numerical tables and standalone report from the released records."""
import base64
import html
import re
from urllib.parse import urlsplit
import mistune
from common import *

P=Path('phase2')
def rows(n):return read(T/n) if (T/n).is_file() else []
def where(rs,**cond):return [r for r in rs if all(r.get(k)==str(v) for k,v in cond.items())]
def num(v,k=2):
    if v in (None,''):return '—'
    return f'{float(v):.{k}f}'
def rng(r,k,n=2):
    if not r.get(k):return '—'
    return f"{num(r[k],n)} [{num(r[k+'_lo'],n)}, {num(r[k+'_hi'],n)}]"
def table(head,body):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join('---' for _ in head)+'|']+['| '+' | '.join(str(v) for v in r)+' |' for r in body])
def median(z,key):
    vals=[float(r[key]) for r in z if r.get(key) not in (None,'')]
    return statistics.median(vals) if vals else None
def span(z,key,fmt=2):
    vals=[float(r[key]) for r in z if r.get(key) not in (None,'')]
    return (f'{num(statistics.median(vals),fmt)} [{num(min(vals),fmt)}, {num(max(vals),fmt)}]' if vals else '—')
def select_num(row,keys):return [num(row.get(k)) for k in keys]

def main():
    out={}
    data=rows('phase1_reaudit.csv')
    out['historical']=table(['框架 / 模型','服务窗口','全局空窗','首活动前','图内','图外内部','末活动后'],[[('vLLM' if r['framework']=='latest' else 'SGLang')+' / '+r['model'],*select_num(r,['window_ms','total_blank_ms','before_first_ms','in_graph_hull_ms','between_activities_outside_hulls_ms','after_last_ms'])] for r in data])
    perf=rows('performance.csv')
    rec=where(perf,B=8,L=1024,mode='native',kind='normal')
    out['serving']=table(['模型','框架 / 入口','进程','TCT ms [范围]','TTFT ms','TPOT ms','输出 token/s'],[[r['model'],r['framework']+' / '+r['interface'],r['blocks'],rng(r,'tct_ms',1),*select_num(r,['ttft_ms','tpot_ms']),num(r['tok_s'],0)] for r in sorted(rec,key=lambda r:(r['model'],r['framework'],r['interface']))])
    rec=where(perf,interface='engine',model='granite',B=8,L=1024,kind='normal')
    out['modes']=table(['Granite 模式','框架','进程','完整波次 ms [范围]','TPOT ms'],[[r['mode'],r['framework'],r['blocks'],rng(r,'tct_ms',1),num(r['tpot_ms'])] for r in rec])
    out['control_interpretation']='在 Granite B8 上，vLLM 原生异步的完整波次为 373.9 ms，同步为 475.5 ms，禁用 Graph 为 1013.6 ms。把整个引擎固定到 1/4 个逻辑 CPU 后分别为 394.4/395.4 ms；仅发布最终输出为 392.8 ms。该工况下，增加 CPU 核数和取消中间输出都没有带来稳定的额外加速。HTTP 与 Engine 的差距在短模型上更敏感，涉及发送、逐请求到达、batch 形成和跨进程输出，差额无法全部归给网络或调度线程。'
    fast=[]
    for m in ['qwen0.5','granite','qwen1.5','llamafp8','llama']:
        runs=where(perf,framework='vllm',interface='engine',model=m,kind='normal',B=8,L=1024)
        base=next(iter(where(runs,mode='native')),{})
        sy=next(iter(where(runs,mode='sync')),{})
        nodes=[r for r in rows('graph_bounds.csv') if r['run'].startswith(m+'_native_node_')]
        impact=100*(1-float(base['tct_ms'])/float(sy['tct_ms'])) if sy and base else None
        fast.append([m,num(base.get('tpot_ms')),num(sy.get('tpot_ms')),num(impact,1),len(nodes),num(median(nodes,'outer_blank_us'),1),num(median(nodes,'pre_next_submit_us'),1)])
    out['fast_models']=table(['原生模型 / B8','异步 TPOT ms','同步 TPOT ms','异步缩短完整波次 %','节点追踪进程','图外空窗 µs/Replay','下一活动 API 开始前空窗 µs/Replay'],fast)+'\n\n完整波次缩短取无 profiler 计时。最后一列对每个空窗定位紧随其后的设备活动与关联主机 API，计算该 API 尚未开始的区间。已提交的设备工作、不同 stream 的依赖和未插桩 CPU 逻辑仍可能阻止执行；接近零意味着该批追踪很少见到主机尚未开始提交下一个被观测活动。'
    hashrows=rows('output_checks.csv');summary=[]
    for arm,title in [('granite_sync_normal','同步'),('granite_full_normal','Full Graph'),('granite_piecewise_normal','Piecewise'),('granite_eager_normal','Eager'),('granite_cores1_normal','单 CPU'),('granite_cores4_normal','四 CPU'),('granite_final_normal','Final only'),('http_vllm_granite','vLLM HTTP'),('sg_granite_normal','SGLang Engine')]:
        z=[r for r in hashrows if r['run'].startswith(arm)]
        summary.append([title,'生成 token ID，vLLM 原生 Engine',sum(int(r['equal']) for r in z),sum(int(r['comparable']) for r in z)])
    z=where(rows('sglang_http_checks.csv'),model='granite')
    if z:summary.append(['SGLang HTTP','完整输出文本，SGLang Engine',sum(int(r['same_text']) for r in z),len(z)])
    out['correctness']='Granite 各模式按相同 prompt、batch 和输出预算比较。不同 backend 和实际组批顺序会改变 BF16 数值路径；摘要匹配范围如下。Eager 与跨服务对比属于等 token 数的性能对照，输出完全一致的 CPU 和调度开关更适合判断严格等结果的增量。\n\n'+table(['运行条件','匹配口径及参考','相同','可比较'],summary)+'\n\n[逐波 token 核验](tables/output_checks.csv) · [SGLang 服务文本核验](tables/sglang_http_checks.csv)'
    cs=where(rows('cpu_exclusive.csv'),kind='hooks')
    csgrp=grouped(cs,['label'])
    out['cpu']=table(['主线程阶段','Granite µs [范围]','Llama µs [范围]'],[[key[0],*[rng(next(iter(where(rs,model=m)),{}),'exclusive_us',1) for m in ['granite','llama']]] for key,rs in sorted(csgrp.items())])
    sched=rows('schedstat.csv')
    out['threadrun']=table(['轻量 hooks，主线程','step 壁钟 µs','实际运行 µs','运行队列 µs','其余时间 µs'],[[m,*[num(median(z,k),1) for k in ['wall_us','running_us','runqueue_us','other_us']]] for m,z in [(m,[r for r in sched if r['run'].startswith(m+'_native_hooks_')]) for m in ['granite','llama']]])+'\n\n运行队列等待接近零的空闲主机提供了一个反例。主要在 GPU 等输出的线程不需要一直占用 CPU；单凭该线程的壁钟不能判断 GPU 被 CPU 饿死。'
    atlas=rows('control_path_ns.csv.gz'); sg=rows('sglang_control_ns.csv.gz')
    align=[]
    for name,sub in [('Granite / vLLM', [r for r in atlas if r['run'].startswith('granite_native_node_')]),('Llama / vLLM',[r for r in atlas if r['run'].startswith('llama_native_node_')]),('Granite / SGLang',sg)]:
        if not sub:continue
        process=[]
        for (run,),zs in grouped(sub,['run']).items():
            stepcount=len({r['step'] for r in zs});device=Counter()
            for r in zs:device[r['device']]+=int(r['ns'])/1000/stepcount
            process.append([sum(device.values()),device['no_activity'],sum(v for k,v in device.items() if 'kernel' in k),sum(v for k,v in device.items() if 'H2D' in k),sum(v for k,v in device.items() if 'D2H' in k)])
        align.append([name,len(process),*[num(statistics.median(v),1) for v in zip(*process)][:3],*[num(statistics.median(v),1) if name.endswith('vLLM') else '—' for v in list(zip(*process))[3:]]])
    out['aligned']=table(['步窗口','进程','窗口 µs','全局空窗 µs','含 kernel µs','含 H2D µs','含 D2H µs'],align)+'\n\n含 kernel、含 copy 的列允许相交。每进程先对步骤求平均，再取跨进程中位数。'
    idlelabels=[]
    for prefix,label,unified in [('granite_native_node','Granite / vLLM',atlas),('llama_native_node','Llama / vLLM',atlas),('sg_granite_decode','Granite / SGLang',sg)]:
        sub=[r for r in unified if r['run'].startswith(prefix)]
        per=[]
        for (run,),zs in grouped(sub,['run']).items():
            n=len({r['step'] for r in zs});times=Counter()
            for r in zs:
                if r['device']=='no_activity':times[r['cpu']]+=int(r['ns'])/1000/n
            per.append(times)
        labels=set().union(*(d.keys() for d in per))
        ordered=sorted(((statistics.median(d[k] for d in per),k) for k in labels),reverse=True)
        for us,k in ordered[:5]:idlelabels.append([label,k,num(us,1)])
    out['aligned']+='\n\n'+table(['跟踪模型','全局空窗同时落入的 CPU 阶段（前五）','每步交集 µs'],idlelabels)+'\n\n交集只回答空窗发生时主线程在做什么。AsyncOutput.get_output 和 process_batch_result 可能正在等待之前发射的计算；移除这一整段主机调用会改变自回归依赖。'
    out['oldgaps']=table(['模型','相邻活动定位','次数','累计 ms','最长 µs','下一 API 开始前 ms'],[[r['model'],r['classification'],r['count'],*select_num(r,['sum_ms','max_us','pre_next_api_ms'])] for r in rows('phase1_gap_class.csv')])
    g=rows('graph_bounds.csv');groups=[(m,k,[r for r in g if r['run'].startswith(m+'_native_'+k+'_')]) for m in ['granite','llama'] for k in ['graph','node','cupti']]
    groups.append(('Granite / SGLang','cupti-decode',[r for r in g if r['run'].startswith('sg_granite_decode_')]))
    out['newgraphs']=table(['模型','仪器','进程','Replay 窗口 µs','图内空窗 µs [范围]','图外空窗 µs','已就绪且全局空 µs [范围]','最大单空窗 µs'],[[m,k,len(rs),num(median(rs,'window_us'),1),span(rs,'inner_blank_us',1),num(median(rs,'outer_blank_us'),1),span(rs,'known_ready_global_blank_us',1),num(max((float(r['max_internal_gap_us']) for r in rs if r.get('max_internal_gap_us')),default=None),2)] for m,k,rs in groups if rs])
    stepdata=where(rows('steady_steps.csv'),B=8,L=1024,mode='native')
    matched=[]
    for model in ['granite','llama']:
        for kind in ['check','graph','node','cupti']:
            for r in where(stepdata,model=model,kind=kind):
                matched.append([model,{'check':'无 profiler（40 token）','graph':'Systems / Graph','node':'Systems / Node','cupti':'独立 CUPTI'}[kind],r['blocks'],rng(r,'wall_us',1)])
    out['disturbance']='同形状、同 40-token 生成预算的独立真实推理，比较第 12–23 步的引擎壁钟。仪器控制函数放在被计时的 engine.step 之外；设备已排队的工作允许重叠。单次相邻节点间隙的增幅和整步延迟的增幅并不相等。[对应进程和全部稳态步](tables/steady_steps.csv)\n\n'+table(['模型','测量方式','进程','主机 step µs [范围]'],matched)
    paired=rows('crossover_paired.csv')
    out['crossover_summary']=''
    if paired:
        display_names={'granite':'Granite 1B','llama':'Llama 8B'}
        verified=[r for r in paired if int(r['blocks'])>=3]
        if verified:
            terms=[f"{display_names.get(r['model'],r['model'])} 的 Graph 耗时增加 {num(r['delta_us'],1)} µs（{num(r['delta_pct'],1)}%）" for r in verified]
            out['crossover_summary']='在同一个冻结的真实 decode 步上开启 CUPTI，CUDA Event 实测 '+'，'.join(terms)+'。无跟踪时的硬件发射损失仍未确定。'
        out['disturbance']+='\n\n在同一个进程的真实第 18 步，保持 Graph 实例、指针、输入和输出不变，按“启用前 → 开启 CUPTI → 关闭后”三段执行。每段 4 次预热、16 次 CUDA Event，逐元素校验隐藏状态。每进程用开启段减去两侧正常段中位数的均值，并独立记录粗粒度 SM 时钟。该干预直接检查采集对同一工作量的净影响；关闭后可能保留状态，因此也公开前后两段。\n\n'+table(['真实冻结 Graph','进程','前 µs','跟踪 µs','后 µs','配对差 µs [范围]','跟踪显示图内空窗 µs'],[[r['model'],r['blocks'],num(r['before_us'],1),num(r['on_us'],1),num(r['after_us'],1),rng(r,'delta_us',1),num(r.get('trace_inner_blank_us'),1)] for r in paired])+'\n\n[同一实例配对](tables/crossover_paired.csv) · [主机提交和时钟](tables/crossover.csv)'
    evidence=rows('node_readiness.csv.gz')
    evidence=[r for r in evidence if '_native_cupti_' in r['run'] or r['run'].startswith('sg_granite_decode_')]
    out['witness']=table(['模型 / 采集','覆盖的实际节点观测','有普通前驱见证','特殊边','根或其他未解析'],[[fam,len(z),sum(r['dependency_class']=='default' for r in z),sum(r['dependency_class']=='programmatic or nondefault edge' for r in z),sum(r['dependency_class'] not in ('default','programmatic or nondefault edge') for r in z)] for fam,z in [(f,[r for r in evidence if r['run'].startswith(f)]) for f in ['granite','llama','sg_granite_decode']] if z])
    ed=rows('edge_checks.csv');ea=[]
    for prefix,label in [('granite_native','vLLM Granite'),('llama_native','vLLM Llama'),('sg_granite_decode','SGLang Granite')]:
        x=[r for r in ed if r['run'].startswith(prefix)]
        if not x:continue
        types=[]
        for typ in ['0','1']:
            subset=where(x,edge_type=typ)
            types.extend([str(sum(int(r['successor_started_before_parent_end']) for r in subset))+'/'+str(sum(int(r['observed_edges']) for r in subset)),num(max(float(r['largest_overlap_us']) for r in subset),3)])
        gb=[r for r in g if r['run'].startswith(prefix) and r['known_ready_global_blank_us']]
        ea.append([label,*types,num(median(gb,'ready_trim_256ns_us'),2),num(median(gb,'ready_trim_1000ns_us'),2)])
    out['edgeaudit']='**用真实边检查时间戳。** 逐次连接能在同一次提交中观测到两端的每条边。SGLang 的程序化边允许后继在前驱 kernel 整体退休前启动，实测有数十微秒重叠。部分 vLLM 轨迹中，普通依赖也出现了最多约 0.26 µs 的表观逆序，不能用单个亚微秒时间戳确定硬件分派原因。进一步把每条就绪见证和每个全局空窗分别从两端各缩去 256 ns 或 1 µs，再重算交集的并集。两种缩减量用来检验结论对时间边界的敏感性。\n\n'+table(['执行路径','普通边逆序/总数','普通边最大重叠 µs','程序边提前/总数','程序边最大重叠 µs','±256 ns 后 µs/Replay','±1 µs 后 µs/Replay'],ea)+'\n\n[逐条实际边与时序](tables/actual_edges.csv.gz) · [每进程边界审计](tables/edge_checks.csv) · [各次 Replay 的敏感性](tables/replays.csv)'
    mi=[r for r in where(rows('micro.csv'),shape='chain',grid=1,rounds=8,stamps=0)]
    out['micro']=table(['节点数','仪器','进程','设备 µs [范围]','主机提交 µs [范围]'],[[r['nodes'],r['mode'],r['blocks'],rng(r,'device_us'),rng(r,'submit_us')] for r in sorted(mi,key=lambda r:(int(r['nodes']),r['mode']))])
    variations=where(rows('micro.csv'),nodes=64,mode='normal',stamps=0)
    out['micro']+='\n\n固定 64 个图节点，无 profiler，观察设备与主机提交如何分别响应拓扑。\n\n'+table(['拓扑','每计算节点 CTA','算术迭代','设备 µs [范围]','提交 µs [范围]'],[[r['shape'],r['grid'],r['rounds'],rng(r,'device_us'),rng(r,'submit_us')] for r in variations])+'\n\n在 114 CTA、8 次迭代下，每八个位置之一改成 pinned H2D 节点，主机提交从 0.98 增到 12.63 µs。单 CTA 分支图虽然主机提交稍慢，设备完成却比串行链更早。这两项证实操作种类和合法并行度都会改变代价。实际 B8 decode 的独立观测中，每次 vLLM Granite/Llama 模型 Replay 各有一次 D2D（2/8 KiB），SGLang Granite 全图未见复制节点；合成 H2D 图的现象不能直接解释真实模型空窗。'
    gpu=rows('first_kv_consumer.csv');copies=rows('physical_copies.csv')
    matched=sum(r['expected_bytes']==r['matched_h2d_bytes'] and int(r['matched_h2d_bytes'])>0 for r in copies)
    observed=[r for r in rows('restore_events.csv') if r['kind']=='cupti' and r.get('first_attention')]
    out['consume']=f"独立 CUPTI 追踪中，{len(gpu)} 次可关联实际 FlashAttention 启动。按 donor 的 job ID 与发射 API 关联，{matched}/{len(copies)} 个搬运作业的 H2D activity 字节合计完全匹配；其余物理完成采用同流拷贝之后的 CUDA Event 上界，保留时钟锚的不确定度。观测可定位到 batch，第一个属于指定 donor 的 CTA 读取时刻仍未知。同轮预算路径允许先调度后完成搬运，其异步完成通知字段留空。[物理拷贝匹配](tables/physical_copies.csv) · [首次消费](tables/first_kv_consumer.csv)\n\n"
    out['consume']+=table(['策略 / 恢复量','独立追踪','准入至首个消费 ms [范围]','准入至 DMA 末端 ms','DMA 末端至首个消费 ms'],[[pol+' / '+str(int(float(size)/2**20))+' MiB',len(rs),span(rs,'admit_to_gpu_ms'),span(rs,'admit_to_dma_ms'),span(rs,'dma_to_gpu_ms')] for (pol,size),rs in sorted(grouped(observed,['policy','bytes']).items())])+'\n\n从准入到 DMA 末端的值为负表示 DMA 先完成。'
    exact=[r for r in observed if r.get('dma_source')=='byte-matched activity']
    if exact:
        out['consume']+=' 其中逐字节匹配到物理 H2D 的原生 128 MiB 追踪，从最后一笔 DMA 实际结束到该 batch 首个 attention 为 '+span(where(exact,policy='native',bytes=134217728),'dma_to_gpu_ms')+' ms。该数字包含实际调度和消费前的必要工作。'
        deltas=[(int(r['post_dma_event'])-int(r['physical_marker']))/1000 for r in exact]
        out['consume']+=f" 同流后置 Event 与字节匹配 activity 尾部的带符号差中位数为 {num(statistics.median(deltas),2)} µs；相同样本的主机时钟锚半宽中位数为 {num(median(exact,'anchor_uncertainty_us'),2)} µs。"
    native_gib=where(exact,policy='native',bytes=1073741824)
    budget_gib=where(exact,policy='budget',bytes=1073741824)
    if len(native_gib)>=3 and len(budget_gib)>=3:
        out['consume']+=f" 对于 1 GiB，同轮预算将最后一笔 H2D 结束至首个 Attention 的中位时间从 {num(median(native_gib,'dma_to_gpu_ms'))} ms 缩短到 {num(median(budget_gib,'dma_to_gpu_ms'))} ms。预算路径在搬运完成前 {num(median(budget_gib,'admit_to_dma_ms'))} ms 已准入，设备消费遵守数据依赖，因此不再经历原生异步路径的通知与下一轮准入。"
    out['intervention_figure']=''
    if paired and native_gib and budget_gib:
        out['intervention_figure']='![同一 Graph 的追踪扰动与同量 KV 的准入干预](figures/causal_controls.png)\n\n左图每条线跟踪同一进程中同一 Graph 的三个采集阶段，纵轴按本进程开启追踪前的耗时归一化。右图按独立批号连接两种策略，起点是核对字节后的最后一笔 H2D 结束，终点是恢复请求所在 batch 首个 Attention 启动。每种模型和策略均有三批。'
    kp=rows('restore_paired.csv')
    kvr=[]
    for (b,l,d,ph),rs in sorted(grouped(where(kp,arm='restore'),['B','L','D','phase']).items(),key=lambda item:tuple(map(int,item[0]))):
        a={r['policy']:r for r in rs}
        kvr.append([f'{b} / {l} / {d} / {ph}',rng(a['early'],'agent_speedup',3),rng(a['budget'],'agent_speedup',3),rng(a['budget'],'wave_speedup',3),num(a['budget']['donor_ttft_gain_ms'])])
    out['kv']=table(['peer 数 / 上下文 / donor 数 / 到达步','早转发 Agent ×','原生预算 Agent ×','原生预算整波 ×','预算节省 donor TTFT ms'],kvr)
    net=where(rows('restore_net.csv'),policy='budget')
    out['negativecontrol']='**GPU 驻留负对照。** 预算对 resident 臂的 donor 首 token 影响很小，但还会改变后续汇总等请求的调度。逐重复计算“恢复臂节省 − 驻留臂节省”，再按进程汇总，避免把这些变化全部归因给首个 donor 的通知。下表以 ms 表示时间缩短，负值表示更慢。peer 的最长 ITL 只是在该波内的最大观测，不估计总体分位数。\n\n'+table(['B / 上下文 / 到达步','恢复 Agent 节省','驻留 Agent 节省','净节省 [范围]','恢复臂最长 peer ITL 节省'],[[f"{r['B']} / {r['L']} / {r['phase']}",num(r['restore_agent_ms']),num(r['resident_agent_ms']),rng(r,'net_agent_ms'),num(r['restore_max_peer_itl_ms'])] for r in net])+'\n\n各列先逐对计算，所以跨进程中位数相减可能不同于配对差中位数。此对照仍受 prefix cache 历史和后续汇总路径影响。[逐波 donor、工具、汇总和 peer](tables/peer_and_agent_phases.csv) · [配对净效应](tables/restore_net.csv)'
    private=rows('private_summary.csv')
    out['contrast_summary']=''
    if private:
        ps=where(private,arm='restore')
        pairchecks=rows('private_summary_pairs.csv')
        paired_units=[r for r in ps if int(r['blocks'])>=3]
        if paired_units:
            ratios=[float(r['agent_speedup']) for r in paired_units]
            waves=[float(r['wave_speedup']) for r in paired_units]
            proved=all(r.get('native_summary_cached') and r.get('budget_summary_cached') and float(r['native_summary_cached'])==float(r['budget_summary_cached'])==0 for r in pairchecks)
            condition='汇总请求实际命中 0 个前缀 token 时' if proved else '为每个汇总请求使用独立前缀命名空间时'
            out['contrast_summary']=f"{condition}，完成三个独立进程对照的 {len(paired_units)} 个工况中，Agent 加速为 **{min(ratios):.3f}–{max(ratios):.3f}×**，整波加速为 {min(waves):.3f}–{max(waves):.3f}×。"
        out['negativecontrol']+='\n\n**直接隔离后续汇总的缓存命中。** 额外的配对运行在完全相同的汇总 token 前使用逐波唯一的 cache_salt，并请求跳过 prefix cache 读取。peer 和 donor 保持原策略。这样可检验上表的多轮收益有多少能在后续请求没有重复前缀可恢复时留下。\n\n'+table(['B / 上下文 / 到达步','预算相对原生 Agent × [范围]','整波 ×','节省 Agent ms','节省 donor TTFT ms','汇总命中 token 原生/预算'],[[f"{r['B']} / {r['L']} / {r['phase']}",rng(r,'agent_speedup',3),num(r['wave_speedup'],3),num(r['agent_gain_ms']),num(r['donor_gain_ms']),num(r.get('native_summary_cached'),0)+' / '+num(r.get('budget_summary_cached'),0)] for r in ps])+f"\n\n该控制的 {sum(int(r['same_hashes']) for r in pairchecks)}/{len(pairchecks)} 对波次所有请求生成摘要一致。[逐波核对](tables/private_summary_pairs.csv) · [计时与范围](tables/private_summary.csv)"
    hot=rows('kernel_exposure.csv');fam=sorted({r['family'] for r in hot})
    out['hot']=table(['算子家族','Granite 独占暴露 % [范围]','Llama 独占暴露 % [范围]'],[[f,*[span([r for r in hot if r['family']==f and r['run'].startswith(m)],'exclusive_device_share_pct',2) for m in ['granite','llama']]] for f in fam])
    counts=[r for r in rows('kernel_counters.csv') if r.get('completed')=='1' and r.get('duration_ns') and float(r['duration_ns'])>0]
    out['counter']=table(['B8 实际 kernel 家族 / eager','样本','NCU 耗时 µs','SM active %','active-warps %','tensor %','HBM 读 MiB','L2 hit %','long scoreboard %','barrier %'],[[f,len(z),num(median(z,'duration_ns')/1000),*[num(median(z,k)) for k in ['sm_pct','occupancy_pct','tensor_pct']],num(median(z,'hbm_read')/2**20) if median(z,'hbm_read') is not None else '—',*[num(median(z,k)) for k in ['l2_hit','long_scoreboard','barrier']]] for (f,),z in sorted(grouped([r for r in counts if '_eager_' in r['run']],['family']).items())])+'\n\nGraph 下 NCU 遇到部分库 kernel 的 LaunchFailed 或缺失指标。改在真实模型 eager decode 上按家族分别过滤；不同路径的计数不回填 Graph。SM 活动、warp occupancy、寄存器、共享内存、wave 数和片上/片外流量覆盖情况可查逐 kernel CSV。warp 等待是在 active warp 口径下统计，不能乘以 TCT 得到可消除时间。[所有 NCU 数据](tables/kernel_counters.csv) · [逐项重放方法](eager_counters.sh)'
    inst=grouped([r for r in counts if '_eager_' in r['run']],['family'])
    if inst:
        out['counter']+='\n\n'+table(['算子','waves / SM','寄存器 / 线程','共享内存 / CTA KiB','SM 活动周期最小 / 最大','HBM 写 MiB','L1 hit %','短记分牌 %'],[[fam,num(median(z,'waves')),num(median(z,'registers'),0),num(median(z,'smem')/1024) if median(z,'smem') is not None else '—',' / '.join(num(median(z,j),0) for j in ['sm_cycles_min','sm_cycles_max']),num(median(z,'hbm_write')/2**20) if median(z,'hbm_write') is not None else '—',num(median(z,'l1_hit')),num(median(z,'short_scoreboard'))] for (fam,),z in sorted(inst.items())])
        invalid=[r for r in counts if any(r.get(k+'_reported') and not r.get(k) for k in ('l2_hit','l1_hit'))]
        if invalid:
            out['counter']+=f'\n\n{len(invalid)} 个单 kernel 观测含超出 0–100% 的缓存命中率。短 kernel 的多遍重放并未给出可解释的比率，表中留空，原值保留在 reported 字段和 NCU 原始 CSV。不能据此判定缓存层次瓶颈。'
        if ('expert GEMM',) in inst:
            z=inst['expert GEMM',]
            out['counter']+=f"\n\n在这组独立运行中，Granite 专家投影每次 HBM 读取约 {num(median(z,'hbm_read')/2**20,1)} MiB，L2 命中 {num(median(z,'l2_hit'),1)}%，long scoreboard 为 {num(median(z,'long_scoreboard'),1)}%。这些量支持访存等待的解释；能从请求上拿回多少还取决于命中、算术强度和下一消费者。"
        if ('KV write',) in inst:
            z=inst['KV write',]
            out['counter']+=f" KV 写入仅 {num(median(z,'waves'))} waves/SM，低 SM 活动率与小 grid 相符。即使将该类写入全部消除，也受前面原生 trace 中相应算子家族占比的限制。"
    if not counts:
        tried=list(R.glob('ncu_eager_*/counters.csv'))
        status=f'逐家族 eager 对照已有 {len(tried)} 份 profiler 输出，其中没有可用的时长计数。' if tried else '逐家族 eager 补测仍在等待共享 GPU 空闲。'
        out['counter']='本轮 Graph 的 NCU 重放未获得有效硬件计数。'+status+'\n\n'+out['counter']
    out['counter']+='\n\n同机第一阶段的独立 B8 对照测得 Granite fused MoE 18.464 µs、SM active 82.63%、长期记分牌 6.62%、barrier 8.62%；Llama KV 写入为 5.920 µs，约 0.04 waves/SM；单独 eager 的 Llama GEMM 为 35.68 µs。这些数值仅作历史交叉核验，软件版本与本轮实例分列。[第一阶段单 kernel 计数器](../results/ncu/) · [第一阶段原始统计](../tables/warp.csv)'
    cta=rows('cta.csv');cost=rows('cta_cost.csv')
    out['cta']=table(['B / 专家投影','CTA / 参与 SM','提前返回','CTA 本体跨度 µs','末次 CTA 启动后 µs','SM 时面积覆盖 %','原生 / 打点 Event µs'],[[r['B']+' / '+r['proj'],num(r['tiles'],0)+' / '+num(r['sms'],0),num(r['early_returns'],0),num(r['span_us']),num(r['remaining_after_last_start_us']),num(r['sm_body_area_pct']), ' / '.join(num(where(cost,B=r['B'],proj=r['proj'],method=x)[0]['us']) for x in ('native','marks'))] for r in sorted(cta,key=lambda t:(int(t['B']),t['proj']))])+'\n\n这里使用真实路由、两次真实专家投影，固定 tile 及数学路径。每个 CTA 用 %globaltimer 与 %smid 记录 body 起止和早退分支，并逐元素比较两个实现的输出。SM 时面积为每个 SM 至少一个 CTA body 运行的并集，只能观察被打点部分。最后一次启动之后仍有 CTA 在做必要计算。Event 包含提交和调度边界，与设备内 body 跨度不同；即使尾部消失，后继还受完整投影、Combine 和下一层约束。[逐 CTA 计时统计](tables/cta.csv) · [寄存器与打点成本](tables/cta_cost.csv)\n\n![真实专家投影的逐 CTA 观测](figures/ctas.png)'
    bounds=where(cta,B=8)
    if bounds:
        ceilings='、'.join(num(r['fixed_body_upper_saving_us']) for r in sorted(bounds,key=lambda v:v['proj']))
        out['cta']+=f'\n\n对这两个被测 B8 投影，假设所有 CTA 本体的实际服务时长保持不变，即使允许无限 SM 并同时启动所有 CTA，每个投影也至少要等最长 CTA 完成。用逐次实测的整体跨度减去最长 CTA，重排最多可节约 {ceilings} µs（跨进程中位数）。这是放宽硬件约束后的局部上限，不能直接乘层数充当真实请求收益。'
    split=where(perf,model='llama',framework='vllm',interface='engine',kind='normal')
    checks=rows('output_checks.csv')
    srows=[]
    for b,l in [(1,1024),(8,1024),(4,4096),(1,16384)]:
        timings=[where(split,B=b,L=l,mode=m)[0] for m in ('native','split1','split8')]
        srows.append([f'{b} / {l}',*[rng(v,'tpot_ms') for v in timings],*['%d/%d'%(sum(int(x['equal']) for x in checks if x['run'].startswith('llama_'+m+'_normal') and x['B']==str(b) and x['L']==str(l)),sum(int(x['comparable']) for x in checks if x['run'].startswith('llama_'+m+'_normal') and x['B']==str(b) and x['L']==str(l))) for m in ('split1','split8')]])
    out['split']=table(['Llama B / 输入','原生 TPOT ms','split≤1 TPOT ms','split≤8 TPOT ms','split≤1 相同生成序列','split≤8 相同生成序列'],srows)+'\n\n改变 FlashAttention 在 Graph 下允许的最大 split 改变 KV 序列方向的并行度和归约。B1/16K 降为 1 后 TPOT 明显增加；B8/1K 的小幅变化不能推广到长上下文。不同归约顺序可以影响 BF16 贪心轨迹，表中摘要按完整 128-token 序列计数。输出不一致的单元未作为等结果加速证据。[输出逐波核对](tables/output_checks.csv)'
    audit=R/'attempts.csv' if (R/'attempts.csv').exists() else Path('local/phase2_attempts.csv')
    attempts=read(audit) if audit.exists() else []
    out['audit']=f"运行审计收录 {len(attempts)} 次启动及 {sum(r['code']!='0' for r in attempts)} 次非零退出；另按独立标记识别到 {sum(r['foreign'].lower()=='true' for r in attempts)} 次有外部上下文的尝试（可与非零退出重合）。包括 CUPTI 多订阅器冲突、Graph v2 特殊依赖、早期 clone 解析修复、守卫识别服务子进程及 NCU 失败。失败样本未参与延迟估计，成功的对应重测具有独立记录。仅保留实际成功采集的硬件指标。"
    if (R/'source_index.csv').is_file():
        out['audit']+=' 源码索引列出了基线中实际执行的调度、结果同步、同步加载预算和 FlashAttention split 配置的匹配行、相对路径与文件校验值。实测版本的 split 上限默认是 32。[运行环境源码定位](raw/source_index.csv)'
    schedules=[
        ('eager 路径 NCU 五类算子', [f'ncu_eager_{m}_{op}_{b}' for m,op in [('granite','expert'),('granite','norm'),('llama','dense'),('llama','attention'),('llama','kv')] for b in range(3)]),
        ('128 MiB CUPTI 13 字节匹配补测',[f'restore_native_cupti_{b}' for b in [1,2,3]]),
        ('1 GiB native / budget 最早 GPU 消费',[f'restore_{p}_cupti_{b}' for p in ['native','budget'] for b in [4,5,6]]),
        ('真实 Graph 同实例关闭 / 开启 / 关闭追踪',[f'{m}_native_probe_{b}' for m in ['granite','llama'] for b in range(3)]),
        ('小 Dense 和 FP8 的节点、同步消融',[f'{m}_native_node_{b}' for m in ['qwen0.5','qwen1.5','llamafp8'] for b in range(3)]+[f'{m}_sync_normal_{b}' for m in ['qwen0.5','llamafp8','llama'] for b in range(3)]),
        ('隔离后续汇总的前缀缓存',[f'summaryprivate_{p}_{b}' for p in ['native','budget'] for b in range(3)]),
        ('Llama 原生 Graph / Node / 无 profiler / 主线程及 Qwen 1.5B 同步',[f'llama_native_{k}_{b}' for k in ['graph','node','check','hooks'] for b in range(3)]+[f'qwen1.5_sync_normal_{b}' for b in range(3)])]
    out['supplement_status']='本次发布还记录了加强验证的覆盖度。下表按成功退出且有完成标记的进程计数，候选工况和异常退出均保留。结论只使用已取得的观测。\n\n'+table(['加强验证','已取得 / 配置进程数'],[[label,f'{sum(complete(R/n) for n in expected)} / {len(expected)}'] for label,expected in schedules])
    md=(P/'report_text.md').read_text(encoding='utf8')
    for k,v in out.items():md=md.replace('{{'+k+'}}',v)
    assert '{{' not in md
    (P/'REPORT.md').write_text(md,encoding='utf8')
    body=mistune.create_markdown(escape=True,plugins=['table'])(md)
    def embed(m):
        filename=m.group(1);raw=(P/filename).read_bytes()
        return 'src="data:image/png;base64,'+base64.b64encode(raw).decode()+'"'
    body=re.sub(r'src="(figures/[^"]+\.png)"',embed,body)
    root='https://github.com/adamsir32/llm-inference-stall-characterization/'
    branch='experiment/phase2-stall-causes'
    def link(m):
        u=html.unescape(m.group(1))
        if urlsplit(u).scheme or u.startswith('#'):return m.group()
        path=(Path('phase2')/u).as_posix();path=__import__('posixpath').normpath(path)
        kind='tree' if (Path(path).is_dir() or u.endswith('/')) else 'blob'
        return 'href="'+root+kind+'/'+branch+'/'+path+'"'
    body=re.sub(r'href="([^"]+)"',link,body)
    css='body{max-width:1050px;margin:2.5rem auto;padding:0 1.3rem;font:16px/1.7 system-ui,sans-serif;color:#182738}h1,h2,h3{line-height:1.35}h2{margin-top:2.4em;border-bottom:1px solid #b9c7cf}table{display:block;overflow-x:auto;border-collapse:collapse;font-size:.88rem}th,td{border-bottom:1px solid #ccd4d9;padding:.4em .65em;text-align:left}th{background:#edf3f6}img{max-width:100%;height:auto}a{color:#075f9e}code{overflow-wrap:anywhere}@media print{body{max-width:none;font-size:10pt}img,table{break-inside:avoid}}'
    (P/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>H100 推理停顿 · Phase 2</title><style>'+css+'</style><main>'+body+'</main></html>',encoding='utf8')
if __name__=='__main__':main()
