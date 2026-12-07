"""Render the Chinese report and self-contained HTML from measurements."""
from common import *
import base64,html,re,posixpath
import mistune
from urllib.parse import urlsplit

def rows(k):return read(T/(k+'.csv'))
def fmt(v,n=2):
    if v is None or v=='':return '—'
    return f'{float(v):,.{n}f}'
def rng(r,k,n=3):
    if not r.get(k):return '—'
    return f"{fmt(r[k],n)} [{fmt(r[k+'_min'],n)}, {fmt(r[k+'_max'],n)}]"
def unit(r,k,div,n=2):return fmt(float(r[k])/div,n) if r.get(k) else '—'
def tab(h,vs):return '\n'.join(['| '+' | '.join(h)+' |','|'+'|'.join('---' for x in h)+'|']+['| '+' | '.join(map(str,v))+' |' for v in vs])
def main():
    out={};mnames={'llama':'Llama BF16','fp8':'Llama FP8','granite':'Granite MoE'};nm=lambda m:mnames.get(m,m)
    ex=rows('exposure');agents=rows('agent');serv=rows('serving');c=rows('causal')
    out['serv']=tab(['模型','B8/1K 完整波次 ms [范围]','TTFT ms','TPOT ms','Agent ms [范围]','AST 工具 ms','命中 / 已索引函数'],[[nm(m),rng(s,'wave_ms',1),fmt(s['ttft_ms']),fmt(s['tpot_ms']),rng(a,'agent_ms',1),fmt(a['tool_ms']),fmt(a['hits'],0)+' / '+fmt(a['indexed'],0)] for m in mnames for s in where(serv,model=m,work='independent',B=8,L=1024) for a in where(agents,model=m)])
    out['ex']=tab(['B8/1K，12 个输出','Llama BF16 ms / %','Llama FP8 ms / %','Granite ms / %'],[[f,*[next((fmt(r['ms'])+' / '+fmt(r['pct_window'],1) for r in where(ex,model=m,family=f,work='independent')),'—') for m in mnames]] for f in ['dense GEMM','expert GEMM','attention','attention reduction','route/align','router/combine','KV write','quantize/scale','norm/fused norm','activation','embedding/rope/index','other elementwise','sample/select','unclassified kernel','no observed activity']])
    phasework=where(rows('phase_family'),work='independent')
    phase_rows=[]
    for model in mnames:
        for phase in ['prefill','mixed','decode']:
            group_rows=sorted(where(phasework,model=model,phase=phase),key=lambda r:float(r['device_ms']),reverse=True)
            if group_rows:
                rank='，'.join(r['family']+' '+fmt(r['share_phase_device'],1)+'%' for r in group_rows[:3])
                phase_rows.append([nm(model),phase,fmt(group_rows[0]['phase_device_ms']),rank])
    out['phase_families']=tab(['B8/1K 短追踪','运行阶段','已归属的独占设备时间 ms','该阶段最大的三个家族及占比'],phase_rows)
    work=rows('operator_work');use=[]
    for m in mnames:
        for ph in ['prefill','mixed','decode']:
            z=where(work,model=m,work='independent',phase=ph,block=0)
            if not z:continue
            total=lambda key:sum(float(r[key]) for r in z if r.get(key))
            use.append([nm(m),ph,fmt(total('useful_dot_flop')/1e12,3),fmt(total('kv_request_bytes_once')/2**30,3),fmt(total('kv_logical_write_bytes')/2**20,2)])
    out['work']=tab(['示例进程 0','阶段','有效矩阵 TFLOP','逐请求 KV 各读一次 GiB','新增 KV MiB'],use)
    q=rows('qkv');out['qkv']=tab(['第一层 QKV','阶段','进程','M×N×K','核数','有效 GFLOP','实际 tensor ops / 有效','HBM 读 / 权重','L2 读请求 / 权重','采样核合计 µs','其中量化 µs'],[[nm(r['model']),r['phase'],r['blocks'],'×'.join(fmt(r[k],0) for k in ['m','n','k']),fmt(r['kernels'],0),unit(r,'useful_flop',1e9,3),rng(r,'exec_ratio'),rng(r,'hbm_to_weight'),rng(r,'l2_to_weight'),unit(r,'duration_ns',1000),unit(r,'quant_ns',1000)] for r in q])
    qtr=rows('qkv_trials')
    side=[]
    for key,ss in sorted(group(qtr,['model','phase']).items()):
        def middle(k):return med([float(x[k]) for x in ss if x.get(k)])
        x=ss[0];hbytes=float(x['weight_bytes'])+2*float(x['m'])*float(x['k'])
        side.append([nm(key[0]),key[1],fmt(hbytes/2**20),fmt(middle('dram_read')/2**20),fmt(middle('dram_write')/2**20),
                     fmt(middle('dram_read')/hbytes,3),fmt(middle('l2_read_sectors')*32/2**20)])
    if side:out['qkv']+='\n\n'+tab(['第一层 QKV','阶段','输入 BF16 与存储权重合计 MiB','HBM 读 MiB','HBM 写 MiB','HBM 读 / 输入与权重','L2 读请求 MiB'],side)+'\n\n输入与权重之和是逻辑字节数。硬件还可能访问量化缩放值、中间缓冲或重读部分操作数，缓存也可以提供数据。特别在 Prefill 中，计数包含大激活矩阵，不能把超过一份权重的所有流量归给权重重读。'
    wh=rows('whole_forward')
    out['full']=tab(['模型','完整 forward 范围','进程','token 行','有用线性 / Attention GFLOP','实际 BF16 / FP8 Tensor GOp','HBM 读 / 写 GiB','L2 读 / L1 返回 GiB','带宽占标称 %'],[[nm(r['model']),r['phase'],r['blocks'],fmt(r['scheduled'],0),unit(r,'linear_useful_flop',1e9,1)+' / '+unit(r,'attn_useful_flop',1e9,1),unit(r,'bf16_tensor_ops',1e9,1)+' / '+unit(r,'fp8_tensor_ops',1e9,1),unit(r,'dram_read',2**30,3)+' / '+unit(r,'dram_write',2**30,3),unit(r,'l2_read_sectors',2**30/32,3)+' / '+unit(r,'l1_return_sectors',2**30/32,3),fmt(r.get('rated_BW_pct'),1)] for r in wh if r['phase'] not in ('shared','private')])
    if len(where(wh,phase='decode'))==3 and len(rows('alias_traffic'))==3:
        out['full']+='\n\n![三种模型的完整 Decode 实际流量及物理页共享前后的访存差](figures/forward_traffic.png)'
    hw=rows('counter_instances');out['sampled']=tab(['路径 / 阶段','选中核','进程','SM active %','tensor %','活跃 warp %','长记分牌 %','barrier %','读 / 写 MiB','L1 LSU 读 / TMA 返回 MiB'],[
        [nm(key[0])+' / '+key[1],key[2]+' / '+key[3],len(set(r['block'] for r in z)),*[fmt(med([float(r[k]) for r in z if r[k]]),1) for k in ['sm_active','tensor_active','warp_occupancy','long_scoreboard','barrier']],fmt(med([float(r['dram_read'])/2**20 for r in z if r['dram_read']]))+' / '+fmt(med([float(r['dram_write'])/2**20 for r in z if r['dram_write']])),fmt(med([float(r['l1_lsu_ld_sectors'])*32/2**20 for r in z if r['l1_lsu_ld_sectors']]))+' / '+fmt(med([float(r['tma_return_bytes'])/2**20 for r in z if r['tma_return_bytes']]))] for key,z in sorted(group([r for r in hw if r['unit']!='forward'],['model','phase','unit','family']).items())])
    rt=rows('route_summary');out['moe']=tab(['实际 B','投影 N×K','路由行','活跃专家','活跃 tile 行 / 有效行','网格 CTA','提前退出 CTA','活跃权重 MiB','按每个行 tile 发起的权重字节 MiB'],[[r['B'],r['N']+'×'+r['K'],fmt(r['T'],0),fmt(r['active'],1),rng(r,'tile_factor',1),fmt(r['grid'],0),fmt(r['empty_ctas'],0),unit(r,'unique_weight_bytes',2**20,1),unit(r,'weight_rowtile_bytes',2**20,1)] for r in sorted(where(rt,stage='single-token'),key=lambda x:(int(x['B']),int(x['K'])))])
    em=rows('matched_experts')
    if em:
        es=stats(em,['operator','phase'],['active_experts','routed','padded','tile_m','tile_flop','tensor_ops','issued_to_tile','hbm_to_distinct_weight'])
        out['moe']+='\n\n把同一输入、同一步、第一层的路由快照和独立 NCU 进程配对，得到以下结果。全层中位数与这里的单层数值可以不同。例如同一 B8 在第一层激活 28 个专家，每个活跃专家至少占一个 16 行 tile。[按层计数配对](tables/matched_experts.csv)\n\n'+tab(['第一层','阶段','进程','有效行 / tile 行','实发 / tile 模型','HBM 读 / 单次活跃权重'],[[r['operator'],r['phase'],r['blocks'],fmt(r['routed'],0)+' / '+fmt(r['padded'],0),rng(r,'issued_to_tile'),rng(r,'hbm_to_distinct_weight')] for r in es])
    er=rows('expert_replay');vals=[]
    for key,z in sorted(group(where(er,stage='single-token',B=8),['mode','N','K']).items()):
        by={r['policy']:r for r in z}
        if 'native' in by:vals.append([key[0],key[1]+'×'+key[2],*[rng(by.get(k,{}),'us',2) for k in ['native','host_free','oracle']]])
    out['oracle']=tab(['B8 缓存条件','投影','原生 µs','静态合法上界 µs','提前知道实际行数 µs'],vals)
    out['tile']=tab(['Granite B','方法','整波加速 [范围]','TPOT 节省 ms','三批相同的完整输出 / 可比输出'],[[r['B'],r['method'],rng(r,'speed'),fmt(r['tpot_gain_ms'],3),str(sum(int(s['equal_output']) for s in where(rows('causal_pairs'),B=r['B'],method=r['method'],rep=1)))+' / '+str(3*int(r['B']))] for r in sorted([r for r in c if r['method'] in ('tile32','tile128','cap')],key=lambda x:(int(x['B']),x['method']))])
    ho=rows('heldout_tiles');out['hold']=tab(['B','前两批选定的方案','训练两批几何平均','第三批独立速度比','第三批完整 ID 相同'],[[r['B'],r['selected'],fmt(r['train_speed'],3),fmt(r['test_speed'],3),r['test_equal']] for r in sorted(ho,key=lambda r:int(r['B']))])
    ac=rows('agent_causal');out['agent_ablate']=tab(['Agent 策略','独立进程','端到端速度比 [范围]','输入、工具返回、两轮完整输出相同比例'],[[r['policy'],r['blocks'],rng(r,'speed'),fmt(r['same_io'],2)] for r in stats(ac,['policy'],['speed','same_io'])])
    out['prefix']=tab(['模型','长度 / 共享输入','按需 / 提前预热命中 token 合计','TTFT 减少 ms','整波加速 [范围]','相同生成 / 每波请求'],[[nm(r['model']),r['L']+' / '+r['work'].split('_')[-1],fmt(r['baseline_cached'],0)+' / '+fmt(r['method_cached'],0),fmt(r['ttft_gain_ms']),rng(r,'speed'),fmt(r['equal_output'],0)+' / '+r['B']] for r in c if r['method']=='cached prefix'])
    al=rows('alias');pg=where(rows('alias_pages'),step=5)
    out['alias']=tab(['B / L','独立进程','共享 / 私有命中 token 合计','共享 / 私有实际页数','整波速度比 [范围]','TPOT 速度比 [范围]','输出相同 / 每波请求'],[[r['B']+' / '+r['L'],r['blocks'],fmt(r['shared_cached'],0)+' / '+fmt(r['private_cached'],0),' / '.join(fmt(med([int(x['unique']) for x in where(pg,work='alias_'+k,B=r['B'],L=r['L'])]),0) for k in ('shared','private')),rng(r,'speed'),rng(r,'decode_speed'),fmt(r['num_equal_outputs'],0)+' / '+r['B']] for r in al])
    steady=rows('alias_steady')
    if steady:
        out['alias']+='\n\n为检查首轮预热是否主导结果，另取每波第 16–55 步相邻引擎返回的 40 个间隔。这一列衡量主机可见的稳态推进速度。\n\n'+tab(['B / L','进程','共享 / 私有稳态间隔 ms','稳态速度比 [范围]'],[[r['B']+' / '+r['L'],r['blocks'],fmt(r['shared_midstep_ms'],3)+' / '+fmt(r['private_midstep_ms'],3),rng(r,'speed')] for r in steady])+'\n\n[逐波稳态间隔](tables/alias_midsteps.csv)'
    source_path=R/'attention_source.json'
    if source_path.is_file():
        evidence=data(source_path)['sources'][0]
        if evidence['symbol']=='common_prefix_len' and not evidence['name_load_lines']:
            out['alias']+='\n\n本机 FA3 元数据构建方法接受 common_prefix_len，但其函数体读取该参数 0 次。结合物理页号和计数器，可确认既有路径已从物理页共享获益；这个源码检查只覆盖该方法。[实际安装源码的 SHA 与使用位置](raw/attention_source.json)'
    at=rows('alias_traffic')
    def atv(k):return med([float(r[k]) for r in at if r.get(k)])
    if at and atv('aliased_prefix_logical_bytes'):
        out['alias']+='\n\n按记录的共享页数、每页 token 数、32 层 BF16 KV 大小计算，别名消除的重复逻辑页足迹为 '+fmt(atv('aliased_prefix_logical_bytes')/1e9,3)+' GB。该口径与私有臂减共享臂的实际 HBM 读差 '+fmt(atv('delta_dram_read')/1e9,3)+' GB 接近。两臂实际 BF16 Tensor 运算的差为 '+fmt(atv('delta_bf16_tensor_ops'),0)+'。这支持物理共享减少实际流量的解释；硬件计数覆盖完整 forward，无法按读指令定位每一字节。'
    if at:out['alias']+='\n\nB8/3072 在完整原生 Decode forward 内，物理共享 / 私有的 HBM 读取为 '+ ' / '.join(fmt(atv(k+'_dram_read')/2**30,3) for k in ('shared','private'))+' GiB，L2 读取请求为 '+' / '.join(fmt(atv(k+'_l2_read_sectors')*32/2**30,3) for k in ('shared','private'))+' GiB。完整 forward 同时包含权重读取，差额只能解释为本次布局干预的总效应。[逐批设备对照](tables/alias_traffic.csv)'
    ds=rows('dsa_chain');dz=where(ds,selector='fi',cache='layer');out['dsa']=tab(['B / L / 共享%','A 独立页 µs','B 共享页 µs','C 连续联合 µs','D 原生 Q2 µs','D/B 加速 [范围]'],[[k[0]+' / '+k[1]+' / '+k[2],*[fmt(next((r['us'] for r in z if r['method']==m),None)) for m in 'ABCD'],rng(next((r for r in z if r['method']=='D'),{}),'speed_vs_shared')] for k,z in sorted(group(dz,['B','L','pct']).items(),key=lambda kv:int(kv[0][0]))])
    dref=where(rows('prior_dsa_traffic'),B=8,L=65536,pct=100,cache='layer')
    out['dsa_hw']=tab(['上轮 B8/64K，100%共享','独立计数进程','HBM 读 MiB','TMA 返回 MiB','评分 µs'],[[r['method'],r['blocks'],unit(r,'dram_B',2**20,2),unit(r,'tma_return_B',2**20,2),unit(r,'duration_ns',1000)] for r in dref])
    sp=where(rows('spec'),client='multiprocess');out['spec']=tab(['核对过的多进程任务','提议 / 接受 / 拒绝','原生 / 投机步数','速度比 [范围]','完整生成摘要相同'],[[r['case'],' / '.join(fmt(r[k],0) for k in ['proposed','accepted','rejected']),fmt(r['baseline_steps'],0)+' / '+fmt(r['verifier_steps'],0),rng(r,'speed'),fmt(r['same_hashes'],2)] for r in sp])
    prior=where(rows('prior_engines'),model='granite');out['prior']=tab(['上一轮 Granite B8 Decode','每次 Replay µs','专家 GEMM µs / Replay 占比','route/align µs','attention 归约 µs'],[[eng,fmt(z[0]['replay_us']),next((fmt(r['us'])+' / '+fmt(r['share'],1)+'%' for r in z if r['family']=='expert GEMM'),'—'),next((fmt(r['us']) for r in z if r['family']=='route/align'),'—'),next((fmt(r['us']) for r in z if r['family']=='attention reduction'),'—')] for (eng,),z in group(prior,['engine']).items()])
    qual=rows('counter_coverage');attempt=read(R/'attempts.csv')
    out['coverage']=f"本轮公开了 {len(complete())} 个成功进程目录。计数器覆盖表中，{sum(int(r['timed_rows'])>0 for r in qual)}/{len(qual)} 个完成目录包含有效的硬件计数行。启动审计记录 {len(attempt)} 次尝试及 {sum(r.get('foreign')=='True' for r in attempt)} 次外来 GPU 上下文中断。每次被中断的运行都从统计中排除。[运行审计](raw/attempts.csv) · [硬件计数覆盖](tables/counter_coverage.csv)"
    out['quantcompare']=tab(['Llama B / L','FP8 / BF16 整波速度比 [范围]','每波输出相同 / 可比'],[[r['B']+' / '+r['L'],rng(r,'speed'),fmt(r['equal_output'],0)+' / '+r['B']] for r in sorted([r for r in c if r['method']=='FP8 vs BF16'],key=lambda x:(int(x['L']),int(x['B'])))])
    sample=rows('selected_math')
    out['sampled_math']=tab(['模型 / 阶段','投影或主核','进程','有效 / 实发 GOp','实发 / 有效 [范围]','HBM 读 / 写 MiB'],[[nm(r['model'])+' / '+r['phase'],r['operator'],r['blocks'],unit(r,'logical_dot_flop',1e9,3)+' / '+unit(r,'observed_tensor_ops',1e9,3),rng(r,'ops_per_logical'),unit(r,'read_bytes',2**20)+' / '+unit(r,'write_bytes',2**20)] for r in sample])
    aux=rows('auxiliary')
    z=[r for r in aux if r['work']=='independent' and r['family'] in ('route/align','router/combine','KV write','quantize/scale','attention reduction','norm/fused norm','activation')]
    out['auxiliary']=tab(['B8/1K 辅助家族','模型','kernel 次数','独占 ms','整波占比 %','整族零耗时的固定时间线上限'],[[r['family'],nm(r['model']),fmt(r['kernel_invocations'],0),fmt(r['ms']),fmt(r['pct_window'],2),fmt(r['ideal_speed'],3)+'×'] for r in sorted(z,key=lambda v:(v['model'],-float(v['pct_window'])))])
    quant=where(ex,model='fp8',work='independent',family='quantize/scale')
    pc=where(c,model='llama',method='cached prefix',L=3072)
    sm=[]
    if pc:sm.append('Llama B8、2816-token 共享前缀，提前预热后完整 48-token 波次达到 '+rng(pc[0],'speed')+'×。按需组已在批内共享 7 份前缀；这一差额来自已有软件机制。')
    if quant:sm.append('在线 FP8 在 B8/1K 短追踪中，输入缩放归约及其融合工作占整波 '+fmt(quant[0]['pct_window'])+'%，三批为 '+fmt(quant[0]['pct_window_min'])+'%–'+fmt(quant[0]['pct_window_max'])+'%。这是可定位的开销，能省下其中多少仍需等输出对照。')
    if ho:sm.append('Granite 逐形状用两批选择原生或调过的专家配置，保留第三批验证；B'+', '.join(r['B'] for r in sorted(ho,key=lambda v:int(v['B'])))+' 对应速度比依次为 '+', '.join(fmt(r['test_speed'],3)+'×' for r in sorted(ho,key=lambda v:int(v['B'])))+'。')
    pads=rows('attention_padding')
    if pads:
        weight='Llama BF16 的 B8/1K Decode Attention 主核在 '+str(len(pads))+' 个独立进程中实发 Tensor 运算为有效 QK/PV 点积的 '+fmt(sum(float(r['observed_to_logical']) for r in pads)/len(pads),2)+' 倍。64×128 tile 的行列取整可逐次重建计数。'
        alt=where(rows('attention_control'),arm='fi_tc',reference='fa3',B=8,L=1024)
        if alt:weight+='同一组固定提示词切换到 FlashInfer Tensor Core 后，48 个输出的完整波次为 '+rng(alt[0],'speed')+'×。'
        sm.insert(0,weight)
    if al and at and atv('aliased_prefix_logical_bytes'):
        strong=max(al,key=lambda r:float(r['speed']))
        samples=rows('alias_pairs')
        matched=sum(int(r['num_equal_outputs']) for r in samples)
        total=sum(int(r['B']) for r in samples)
        sm.insert(0,'在相同命中量下，现有物理 KV 页共享使 B'+strong['B']+'/'+strong['L']+' 整波达到 '+rng(strong,'speed')+'×。全部配对波次中 '+str(matched)+'/'+str(total)+' 个生成序列完全一致。B8/3072 每次完整 Decode forward 的 HBM 读中位数减少 '+fmt(atv('delta_dram_read')/1e9,3)+' GB。')
    out['summary']='\n\n'.join('- '+v for v in sm)
    pad=rows('attention_padding'); ctrl=rows('attention_control')
    section=[]
    if pad:
        y=pad[0]
        section.append(f"B8 Decode 的第一层 FlashAttention 主核采用 {y['tile_m']}×{y['tile_n']}×{y['tile_k']} tile。每个 KV 头只有 {y['q_per_kv']} 个有效 Query 头。按完整 tile 计算的 Q 方向放大为 {fmt(y['query_rounding'],1)}×，实际上下文沿 K/V 序列向上取整为 {fmt(y['context_rounding'],3)}×。在 {len(pad)} 个独立进程中，计数器与几何模型之比为 {fmt(min(float(r['observed_to_model']) for r in pad),4)}–{fmt(max(float(r['observed_to_model']) for r in pad),4)}。具体长度、计数和可重算公式见[逐次核对](tables/attention_padding.csv)。")
        section.append('这个比值度量 tensor 数学工作。消除填充也可能失去 Tensor Core 吞吐、KV 复用和已有流水线。为验证净效应，在发现该现象后增加三种运行条件：原生 FA3、FlashInfer 的 Tensor Core decode、同一 FlashInfer 包装器的 CUDA Core decode。后两者共用预填充后端、输入、KV 精度与调度。每批轮换三臂顺序，并核对请求输出以及工具反馈。初始 93 个进程与这组追加验证分列。')
    if ctrl:
        timing=where(rows('attention_control_trials'),rep=1)
        results=[]
        for r in ctrl:
            z=where(timing,arm=r['arm'],reference=r['reference'],B=r['B'],L=r['L'])
            matched=sum(int(x['equal_outputs']) for x in z)
            results.append([r['arm']+' / '+r['reference'],r['B']+' / '+r['L'],r['blocks'],rng(r,'speed'),rng(r,'tpot_speed'),str(matched)+' / '+str(len(z)*int(r['B']))])
        section.append(tab(['对照 / 基线','B / L','进程','整波速度比 [范围]','TPOT 速度比 [范围]','全部进程完整生成相同 / 请求数'],results))
    az=rows('attention_control_agent')
    if az:
        section.append(tab(['两轮 Agent 对照 / 基线','独立进程','端到端速度比 [范围]','完整输入/输出及工具结果相同的比例'],[[r['arm']+' / '+r['reference'],r['blocks'],rng(r,'speed'),fmt(r['same_io'],2)] for r in stats(az,['arm','reference'],['speed','same_io'])]))
    section.append('[成对请求计时](tables/attention_control_trials.csv) · [后端 kernel 符号](tables/attention_control_symbols.csv.gz) · [两轮 Agent 对照](tables/attention_control_agent.csv)')
    dev=where(rows('attention_control_device'),phase='decode')
    if dev:section.append('每个实现另开一个 CUPTI 进程，按真正的算子启动归属统计 B8/1K 稳态 Decode。下表使用设备 kernel 时长之和；普通端到端计时取自另外三个进程。不同实现可以使用不同数量的主核或归约。\n\n'+tab(['后端','kernel 家族','次数','设备总和 µs','每次均值 µs'],[[r['arm'],r['family'],r['kernel_calls'],fmt(r['sum_us']),fmt(r['mean_us'])] for r in dev])+'\n\n[设备记录](tables/attention_control_device.csv)')
    family_time=where(ex,model='llama',work='independent',family='attention')
    if family_time:
        f=float(family_time[0]['pct_window'])/100
        if 0<f<1:
            section.append('原生 B8/1K、12 个输出的三个短追踪中，所有阶段 Attention 主核合计占整波 '+fmt(100*f,2)+'%。令这些主核全部耗时为零、固定其余时间时，整波上限为 '+fmt(1/(1-f),3)+'×。仅靠这部分要使整波达到 1.05×，需消除其 '+fmt(100*(1-1/1.05)/f,1)+'% 耗时。Decode 单层主核只是其中一部分。该界限只适用于这个短波次；普通 48 输出波次以独立实测为准。')
    if ctrl:section.append('![实发计算量与成熟 FlashInfer 两条路径的整波效果](figures/attention_control.png)')
    out['attention_test']='\n\n'.join(section)
    prevaux=rows('prior_auxiliary_counters')
    if prevaux:out['auxiliary']+='\n\n同机上一轮 eager 采样能进一步观察 KV 写入和归一化的物理事务。以下为三进程各一个选定核的中位数。写事务可以在计数范围结束后回写，单核 HBM 写小于逻辑写不等于跳过写入。\n\n'+tab(['既有模型 / 核','进程','核时长 µs','HBM 读 / 写 KiB','L2 读 KiB','活跃 warp %'],[[nm(r['model'])+' / '+r['family'],r['blocks'],unit(r,'duration_ns',1000),unit(r,'hbm_read',1024)+' / '+unit(r,'hbm_write',1024),unit(r,'l2_read_sectors',1024/32),fmt(r['occupancy_pct'],1)] for r in prevaux])+'\n\n[上轮逐次硬件计数](../phase2/tables/kernel_counters.csv)'
    from interpret import findings
    out['decisions']=findings(rows,rng,fmt,tab)
    cover=rows('coverage');success=sum(int(r['usable']) for r in cover)
    supplementary=len(complete('attn_*'))
    complete_run=success==len(cover) and bool(cover) and supplementary==12
    covtab=tab(['实验组','有可用测量的进程 / 计划数'],[[k[0],str(sum(int(r['usable']) for r in items))+' / '+str(len(items))] for k,items in group(cover,['group']).items()])
    out['coverage']+='\n\n'+covtab+'\n\n[逐任务完成清单](tables/coverage.csv)'
    out['status']=('**完整发布。** ' if complete_run else '**阶段性实测报告。** ')+f"初始计划 {success}/{len(cover)} 个进程有可用测量，追加的 Attention 对照完成 {supplementary}/12 个进程。"+('' if complete_run else '在外部 GPU 作业占用时，守卫每半小时检查一次。以下各节分别说明已测结果和待测项目。')
    if not ds:
        anchor=where(read(P/'reference/dsa/tables/anchor.csv'),scope='chain_fi',cache='cold')
        old=[]
        for k,z in sorted(group(anchor,['B','L','pct','G']).items(),key=lambda a:tuple(map(int,a[0]))):
            pp={r['method']:float(r['us']) for r in z}
            if 'B' in pp and 'D' in pp:old.append(['/'.join(k),fmt(pp['B']),fmt(pp['D']),fmt(pp['B']/pp['D'],3)])
        out['dsa']='本次新种子的跨层干扰对照仍在队列中。以下仅为已归档同机冷缓存、精确 FlashInfer 选择的链时间；21 次测量按归档统计口径汇总。\n\n'+tab(['上轮 B/L/共享%/组','共享 Q1 µs','共享 Q2 µs','单层速度比'],old)
    crashed=[r for r in attempt if r['attempt'].startswith('range_') and 'profiler process segfault' in r.get('reason','')]
    if not wh:out['full']='尚无可用的完整 forward application-range 计数，下节单核计数不能覆盖整步。'
    if crashed:out['full']+='\n\n原版 NCU 2025.1.1 的 '+str(len(crashed))+' 个范围采集尝试在引擎初始化时发生段错误，栈中首个 CUDA 驱动调用为 cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags。发生时尚未到达选定 forward。仅在实验目录解包 CUDA 13 对应的 NCU 2025.3.1 进行复核。单核三批数据来自成功运行的独立进程。[逐次审计](raw/attempts.csv) · [工具安装与校验](install_range_tool.sh)'
    if not sample:out['sampled_math']='专家和 Attention 的新 NCU 计数仍待采集。'
    if not al:out['alias']='等命中量的共享页与私有页对照仍待采集，提前预热实验不能回答 Decode 的物理别名收益。'
    if not er:out['oracle']='首轮已写出完整路由表并通过 24 层、有效行及启动上界核对。随后在独立回放中给 inference tensor 写入 NaN 时失败，未产生可用的正确性或时延结果。修复版本把回放置于 inference_mode。'
    if not ac:out['agent_ablate']='专家配置对两轮 Agent 的完整输出和 TCT 对照仍待测量。'
    md=(P/'report_text.md').read_text(encoding='utf8')
    if not ds:
        md=md.replace('![Dense 等命中页面与 DSA 单层的不同分母](figures/reuse.png)','')
    for k,v in out.items():md=md.replace('{{'+k+'}}',v)
    if '{{' in md:raise ValueError('unfilled report section')
    (P/'REPORT.md').write_text(md,encoding='utf8')
    body=mistune.create_markdown(escape=True,plugins=['table'])(md)
    def img(m):
        p=P/m.group(1);return 'src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'"' if p.is_file() else m.group()
    body=re.sub(r'src="(figures/[^"]+\.png)"',img,body)
    def link(m):
        u=html.unescape(m.group(1))
        if urlsplit(u).scheme or u.startswith('#'):return m.group()
        path=posixpath.normpath('study/'+u);kind='tree' if Path(path).is_dir() else 'blob'
        return f'href="https://github.com/adamsir32/llm-inference-stall-characterization/{kind}/experiment/h100-work-accounting/{path}"'
    body=re.sub(r'href="([^"]+)"',link,body)
    css='body{max-width:1090px;margin:2rem auto;padding:0 1.3rem;font:16px/1.7 system-ui,sans-serif;color:#152739}h1,h2,h3{line-height:1.32}h2{border-bottom:1px solid #c8d4d9;margin-top:2.4rem}img{max-width:100%;height:auto}table{display:block;overflow:auto;border-collapse:collapse;font-size:.86rem}td,th{text-align:left;padding:.4rem .65rem;border-bottom:1px solid #d1dce1}th{background:#edf3f5}a{color:#00669a}code{overflow-wrap:anywhere}'
    (P/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>H100 推理工作量普查</title><style>'+css+'</style><main>'+body+'</main></html>',encoding='utf8')
if __name__=='__main__':main()
