"""Quantify observable effects for this hardware and the corresponding decision boundaries."""
from common import *


def findings(rows, rng, fmt, tab):
    evidence=[]
    q=where(rows('qkv'),model='llama',phase='decode')
    if q:
        z=q[0]
        evidence.append(['Dense QKV',f"共 {z['blocks']} 个独立进程，B8 的 BF16 投影实发 tensor ops / 有效 FLOPs 为 {rng(z,'exec_ratio')}，HBM 读 / 权重为 {rng(z,'hbm_to_weight',5)}。",'这一形状缺少消除 HBM 重读的证据。额外 L2 请求需要单独找到能减少延迟的组织方式。'])
    routes=where(rows('route_summary'),B=8,stage='single-token',N=1024,K=1024)
    if routes:
        rr=routes[0]
        pol=where(rows('heldout_tiles'),B=8)
        more=f"训练批次所选 {pol[0]['selected']} 在留出批的速度比为 {fmt(pol[0]['test_speed'],3)}×。" if pol else ''
        evidence.append(['专家 padding 与 CTA',f"B8 gate/up 活跃 tile 行数是有效行的 {fmt(rr['tile_factor'],1)} 倍。"+more,'按形状保留能复现的配置收益。稀疏路由仍要读取每个活跃专家的权重，填充 FLOPs 无法等比例兑换为端到端时间。'])
    a=rows('alias')
    if a:
        eligible=[r for r in a if float(r['equal_cache'])==float(r['equal_input'])==1 and float(r['num_equal_outputs'])==int(r['B'])]
        values=[float(r['decode_speed']) for r in eligible]
        result=f"在 {len(values)} 个等输入、等命中且每请求输出一致的形状中，Decode TPOT 速度比为 {min(values):.3f}–{max(values):.3f}×。" if values else '受测形状未同时满足三项语义校验。'
        evidence.append(['物理 KV 别名',result,'适用域为 1K/3K 上下文。判断是否进一步设计共享读取，应同时查看完整波次、实际页号及流量。'])
    ds=where(rows('dsa_chain'),method='D',selector='fi',cache='layer')
    if ds:
        best=max(ds,key=lambda r:float(r['speed_vs_shared']));s=float(best['speed_vs_shared'])
        share=100*(1-1/1.05)/(1-1/s) if s>1 else None
        req=(f"理想串行换算下，即使每次都达到该速度，原始模型时间中也至少需 {share:.1f}% 属于这一受益链，才可能达到整模型 1.05×。" if share is not None else '该组测量未显示单层加速。')
        if share is not None and share>100:req='按这些中位数，即使整模型时间全部落在最有利的链上，速度比也达不到 1.05×。'
        worst=min(ds,key=lambda r:float(r['speed_vs_shared']))
        evidence.append(['稀疏 Indexer 跨请求',f"跨层干扰下最有利的测试点 B{best['B']}/{int(best['L'])//1024}K/{best['pct']}% 的完整单层速度比为 {rng(best,'speed_vs_shared')}×。最低为 B{worst['B']}/{int(worst['L'])//1024}K/{worst['pct']}% 的 {rng(worst,'speed_vs_shared')}×。",req+'生产轨迹出现频率和整模型收益未知。'])
    evidence.append(['投机、辅助与同步','投机测试保留拒绝的 token；辅助算子按独占时间逐符号计数，直接前驱与融合输出不足以逐次区分的部分记为 Unknown。','减少验证步、融合中间张量或降低长记分牌计数都需要完整输出与整步时延对照。当前数据没有给出新的硬件机制收益。'])
    controls=rows('attention_control')
    target=where(controls,arm='fi_simt',reference='fi_tc',B=8,L=1024)
    if target:
        r=target[0]
        evidence.insert(1,['GQA Decode 计算填充','B8/1K 同一 FlashInfer 包装器切换计算路径，整波为 '+rng(r,'speed')+'×，TPOT 为 '+rng(r,'tpot_speed')+'×。逐请求数值一致性和各形状结果见第 4 节。','比较包含后端自身的访存、归约和数值顺序。等输出且超越两种成熟路径的增量收益仍未知。'])
    table=tab(['方向','实测与界限','研究判断'],evidence)
    return table+'\n\n**立项判断。** 本轮没有得到一种超越受测成熟基线、保持完整输出并可重复改善真实 Agent 至少 5% 的新机制。建议停止新硬件或复杂调度器开发。若开展下一项低成本证伪，优先检查小批 GQA 在目标服务流量中占用的真实时间，再决定是否测试保持输出的分块。其次为在线 FP8 缩放，需要同一精度与融合语义的强基线。两项的可实现端到端增益均未得到验证。'
