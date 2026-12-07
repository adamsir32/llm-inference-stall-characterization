"""Keep measured hierarchy transactions and tensor operations separate from logical operands."""
from common import *
from ledger import family
import io,re
metrics={
 'duration_ns':'gpu__time_duration.sum','dram_read':'dram__bytes_read.sum','dram_write':'dram__bytes_write.sum',
 'l2_read_sectors':'lts__t_sectors_op_read.sum','l2_write_sectors':'lts__t_sectors_op_write.sum',
 'l1_lsu_ld_sectors':'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum','tma_return_bytes':'l1tex__m_xbar2l1tex_read_bytes_mem_global_op_tma_ld.sum',
 'l1_return_sectors':'l1tex__m_xbar2l1tex_read_sectors.sum','l2_hit_pct':'lts__t_sector_hit_rate.pct',
 'bf16_tensor_ops':'sm__ops_path_tensor_src_bf16_dst_fp32.sum','fp8_tensor_ops':'sm__ops_path_tensor_src_fp8.sum',
 'tensor_inst':'sm__inst_executed_pipe_tensor.sum','sm_active':'sm__cycles_active.avg.pct_of_peak_sustained_elapsed',
 'tensor_active':'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed','warp_occupancy':'sm__warps_active.avg.pct_of_peak_sustained_active',
 'long_scoreboard':'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct','barrier':'smsp__warp_issue_stalled_barrier_per_warp_active.pct',
 'registers':'launch__registers_per_thread','smem':'launch__shared_mem_per_block_allocated','waves':'launch__waves_per_multiprocessor'}
def measured(path):
    lines=path.read_text(errors='replace').splitlines();start=next((i for i,r in enumerate(lines) if r.startswith('"ID"')),None)
    if start is None:return []
    return [r for r in csv.DictReader(lines[start:]) if (r.get('ID') or '').isdigit()]
def main():
    counters=[];surfaces=[];regional=[];quality=[]
    for p in complete():
        path=p/'counters.csv'
        if not path.exists():continue
        info=data(p/'done.json');table=measured(path);tag=p.name.split('_')
        region=tag[0]=='range'
        unit='forward' if region else tag[3]
        observed=0;operand=data(p/'operand.json') if (p/'operand.json').exists() else {}
        for row in table:
            fields={k:val(row.get(v)) for k,v in metrics.items()}
            if not fields['duration_ns']:continue
            observed+=1
            name=row.get('Kernel Name') or row.get('Range Name') or '<range>'
            key=dict(run=p.name,block=info['block'],model=info['model'],phase=tag[2],unit=unit)
            symbol=family(name);r=dict(key,kernel=name,family=symbol,grid=row.get('Grid Size'),CTA=row.get('Block Size'),**fields)
            if r['dram_read'] is not None and r['dram_write'] is not None:r['dram_GB_s']=(r['dram_read']+r['dram_write'])/r['duration_ns']
            if r.get('dram_GB_s') is not None:r['rated_BW_pct']=100*r['dram_GB_s']/2000
            for k in ['l2_hit_pct','tensor_active','warp_occupancy','sm_active','barrier','long_scoreboard']:
                if r[k] is not None and not 0<=r[k]<=100:r[k]=None
            if unit=='qkv' and operand:
                m=operand['input_shape'][0];k=operand['input_shape'][-1];n=operand['out_features'] or 6144
                useful=2*m*n*k
                dtype=operand['weight_dtype'];weight=n*k*(1 if 'float8' in dtype else 2)
                r.update(qkv_m=m,qkv_n=n,qkv_k=k,weight_dtype=dtype,projection_useful_flop=useful,projection_weight_bytes=weight)
            counters.append(r)
            if region:
                selected=data(p/'selected.json');config=data(p/'model.json');h=config['hidden_size'];qd=h//config['num_attention_heads'];hq=config['num_attention_heads'];hk=config['num_key_value_heads'];layers=config['num_hidden_layers'];mi=config['intermediate_size'];top=config['num_experts_per_tok'] or 1;e=config['num_local_experts'] or 0
                nums=list(selected['counts'].values());tokens=sum(nums);prompt=selected['phase'] in ('prefill','agent')
                # Find each decode request's exact position using its own scheduled history.
                history=Counter();pairs=None;logical_kv=None
                if prompt:
                    pairs=sum(n*(n+1)//2 for n in nums);logical_kv=tokens
                else:
                    reqs={r['rid']:int(r['cached'] or 0) for r in read(p/'requests.csv') if r['work']==selected['work']}
                    for rid in selected['counts']:history[rid]=reqs.get(rid,reqs.get(rid.rsplit('-',1)[0],0))
                    for c in read(p/'calls.csv'):
                        if c['work']!=selected['work']:continue
                        ns=json.loads(c['counts']);step=int(c['step'])
                        if step==selected['step']:
                            pairs=sum(n*history[x]+n*(n+1)//2 for x,n in ns.items());logical_kv=sum(history[x]+n for x,n in ns.items());break
                        history.update(ns)
                # Only sums transformer products. LM head and sampling execute outside this runner region or as backend-specific work.
                linear=(2*tokens*h*(hq+2*hk)*qd+2*tokens*h*h+6*tokens*h*mi*top+2*tokens*h*e)*layers
                regional.append(dict(r,scheduled=tokens,requests=len(nums),linear_useful_flop=linear,attn_useful_flop=4*hq*qd*pairs*layers if pairs is not None else None,kv_req_bytes_once=4*hk*qd*layers*logical_kv if logical_kv is not None else None))
        quality.append(dict(run=p.name,parsed_rows=len(table),timed_rows=observed,profile_region='native forward' if region else 'eager sample'))
    for key,z in group([r for r in counters if r['unit']=='qkv'],['model','block','phase']).items():
        f=z[0]['projection_useful_flop'];w=z[0]['projection_weight_bytes']
        def total(k):
            v=[r[k] for r in z];return sum(v) if all(x is not None for x in v) else None
        dt=total('duration_ns')
        r=dict(zip(['model','block','phase'],key),m=z[0]['qkv_m'],n=z[0]['qkv_n'],k=z[0]['qkv_k'],weight_bytes=w,useful_flop=f,kernels=len(z),duration_ns=dt,quant_ns=sum(x['duration_ns'] for x in z if x['family']=='quantize/scale'))
        for k in ['dram_read','dram_write','bf16_tensor_ops','fp8_tensor_ops','l2_read_sectors','l2_write_sectors','l1_lsu_ld_sectors','tma_return_bytes']:
            r[k]=total(k)
        tensor=r['fp8_tensor_ops'] if r['model']=='fp8' else r['bf16_tensor_ops']
        r.update(exec_ratio=tensor/f if tensor is not None else None,hbm_to_weight=r['dram_read']/w if r['dram_read'] is not None else None,l2_to_weight=r['l2_read_sectors']*32/w if r['l2_read_sectors'] is not None else None)
        surfaces.append(r)
    write('counter_coverage.csv',quality);write('counter_instances.csv',counters);write('whole_forward_trials.csv',regional);write('qkv_trials.csv',surfaces)
    write('qkv.csv',stats(surfaces,['model','phase'],['m','n','k','useful_flop','weight_bytes','kernels','quant_ns','duration_ns','exec_ratio','hbm_to_weight','l2_to_weight','dram_read','dram_write','l1_lsu_ld_sectors','tma_return_bytes']))
    write('whole_forward.csv',stats(regional,['model','phase'],['duration_ns','scheduled','requests','linear_useful_flop','attn_useful_flop','dram_read','dram_write','l2_read_sectors','l2_write_sectors','l1_return_sectors','bf16_tensor_ops','fp8_tensor_ops','tensor_active','rated_BW_pct','kv_req_bytes_once']))
if __name__=='__main__':main()
