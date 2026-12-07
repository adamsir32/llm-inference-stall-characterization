"""Actual launch/resource counters, CTA intervals and deliberately optimistic time ceilings."""
from common import *
import re
def metric(x):
    try:
        v=float(x.replace(',',''));return v if math.isfinite(v) else None
    except (AttributeError,ValueError):return None
def family(name):
    low=name.lower()
    if 'align' in low and 'moe' in low:return 'MoE dispatch'
    if 'fused_moe' in low:return 'expert GEMM'
    if 'moe_sum' in low or 'topkgating' in low:return 'routing/combine'
    if 'reshape_and_cache' in low or 'concat_and_cache' in low:return 'KV write'
    if any(v in low for v in ['norm','rotary','silu','act_and_mul']):return 'norm/elementwise'
    if any(v in low for v in ['flashattnfwd','flash_fwd','fmha','attentionkernel','batchdecodewithpagedkv','batchprefillwithpagedkv','attention_kernel']):return 'attention'
    if any(v in low for v in ['nvjet','gemv','gemm','matmul']):return 'dense GEMM'
    return 'other'
def main():
    cnt=[];cta=[];over=[];hot=[];metrics={'duration_ns':'gpu__time_duration.sum','sm_pct':'sm__cycles_active.avg.pct_of_peak_sustained_elapsed','sm_cycles_min':'sm__cycles_active.min','sm_cycles_max':'sm__cycles_active.max','occupancy_pct':'sm__warps_active.avg.pct_of_peak_sustained_active','tensor_pct':'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed','hbm_read':'dram__bytes_read.sum','hbm_write':'dram__bytes_write.sum','l2_read_sectors':'lts__t_sectors_op_read.sum','l2_hit':'lts__t_sector_hit_rate.pct','l1_hit':'l1tex__t_sector_hit_rate.pct','waves':'launch__waves_per_multiprocessor','registers':'launch__registers_per_thread','smem':'launch__shared_mem_per_block_allocated','long_scoreboard':'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct','short_scoreboard':'smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct','barrier':'smsp__warp_issue_stalled_barrier_per_warp_active.pct'}
    for path in sorted(R.glob('ncu*/*.csv')):
        if path.name!='counters.csv' or '_partial_' in path.parent.name:continue
        lines=path.read_text(errors='replace').splitlines();i=next((i for i,l in enumerate(lines) if l.startswith('"ID"')),None)
        if i is None:continue
        for r in csv.DictReader(lines[i:]):
            if not (r.get('ID') or '').isdigit():continue
            m={key:metric(r.get(field)) for key,field in metrics.items()}
            for k in ('l2_hit','l1_hit'):
                m[k+'_reported']=m[k]
                if m[k] is not None and not 0<=m[k]<=100:m[k]=None
            cnt.append(dict(run=path.parent.name,completed=int(complete(path.parent)),kernel=r['Kernel Name'],family=family(r['Kernel Name']),grid=r.get('Grid Size'),cta=r.get('Block Size'),**m))
    write('kernel_counters.csv',cnt)
    for p in R.glob('*_cta_*'):
        if not complete(p):continue
        times=read(p/'cta_timing.csv');marks=read(p/('cta_marks.csv.gz' if (p/'cta_marks.csv.gz').exists() else 'cta_marks.csv'))
        for (b,proj,rep),rs in grouped(marks,['B','proj','rep']).items():
            start=min(int(r['start']) for r in rs);end=max(int(r['end']) for r in rs);last=max(int(r['start']) for r in rs);span=end-start
            by=grouped(rs,['sm']);busy=sum(sum(y-x for x,y in merge([(int(r['start']),int(r['end'])) for r in group])) for group in by.values())
            longest=max(int(r['end'])-int(r['start']) for r in rs)
            cta.append(dict(block=int(p.name.split('_')[-1]),B=b,proj=proj,rep=rep,tiles=len(rs),sms=len(by),early_returns=sum(r['exit']!='0' for r in rs),span_us=span/1e3,remaining_after_last_start_us=(end-last)/1e3,sm_body_area_pct=100*busy/(114*span),longest_cta_us=longest/1e3,fixed_body_upper_saving_us=(span-longest)/1e3))
        for r in times:over.append(dict(block=int(p.name.split('_')[-1]),**r))
    aggregate('cta',cta,['B','proj'],['tiles','sms','early_returns','span_us','remaining_after_last_start_us','sm_body_area_pct','longest_cta_us','fixed_body_upper_saving_us'])
    aggregate('cta_cost',over,['B','proj','method'],['us','regs','shared','warps','M','N','K'])
    # Each scope: actual real trace, union of intervals and exposure after removing only that family.
    for p in R.glob('*_native_node_*'):
        if not complete(p) or not (p/'nsys.csv.gz').exists():continue
        from graph_analysis import records
        rs=records(p);symbols={r['id']:r['demangled'] for r in read(p/'symbols.csv.gz')} if (p/'symbols.csv.gz').exists() else {}
        steps=[r for r in read(T/'replays.csv') if r['run']==p.name]
        if not steps:continue
        lo=int(steps[0]['first']);hi=int(steps[-1]['successor_first']);z=[]
        for r in rs:
            if r['kind'] not in ('kernel','copy','set') or r['end']<=lo or r['start']>=hi:continue
            label=family(symbols.get(r.get('symbol')) or r['name']) if r['kind']=='kernel' else r['kind']
            z.append((max(lo,r['start']),min(hi,r['end']),label))
        busy=merge([(x,y) for x,y,k in z]);covered=sum(y-x for x,y in busy)
        for k in sorted(set(k for x,y,k in z)):
            part=merge([(x,y) for x,y,cls in z if cls==k])
            rest=merge([(x,y) for x,y,cls in z if cls!=k])
            standalone=sum(y-x for x,y in part);exclusive=covered-sum(y-x for x,y in rest)
            hot.append(dict(run=p.name,family=k,window_us=(hi-lo)/1000,busy_us=standalone/1000,exclusive_us=exclusive/1000,whole_family_share_pct=100*standalone/(hi-lo),exclusive_device_share_pct=100*exclusive/(hi-lo)))
    write('kernel_exposure.csv',hot)
if __name__=='__main__':main()
