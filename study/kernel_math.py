"""Pair the first real eager expert projections and attention kernel with scheduled operand counts."""
from common import *
from ledger import workload


def main():
    trials = []
    for (name,), z in group(read(T/'counter_instances.csv'), ['run']).items():
        unit=z[0]['unit']
        if unit not in ('expert','attention'):
            continue
        model,block,phase=(z[0][k] for k in ('model','block','phase'))
        p=R/name
        cfg=data(p/'model.json')
        effective,checks,calls=workload(p,model,int(block))
        assert all(row['extra']==0 for row in checks)
        step=0 if phase=='prefill' else 5
        row=next(row for row in effective if row['operator']=='attention QK/PV' and row['work']=='independent' and row['step']==step)
        t=row['scheduled'];h=cfg['hidden_size'];i=cfg['intermediate_size'];top=cfg['num_experts_per_tok']
        if unit=='expert':
            if len(z)!=2:
                continue
            items=[('expert gate/up',2*t*top*h*2*i),('expert down',2*t*top*h*i)]
        else:
            items=[('attention main (one selected kernel)',row['useful_dot_flop']//cfg['num_hidden_layers'])]
        for hardware,(op,useful) in zip(z,items):
            ops=val(hardware['bf16_tensor_ops']);hbm=val(hardware['dram_read'])
            trials.append(dict(run=name,model=model,block=block,phase=phase,operator=op,scheduled_rows=t,logical_dot_flop=useful,observed_tensor_ops=ops,ops_per_logical=ops/useful if ops is not None else None,read_bytes=hbm,write_bytes=val(hardware['dram_write']),time_ns=val(hardware['duration_ns']),kernel=hardware['kernel']))
    matched=[]
    routes=read(T/'route_work.csv.gz')
    for entry in trials:
        if not entry['operator'].startswith('expert '):continue
        is_gate=entry['operator']=='expert gate/up'
        step=5 if entry['phase']=='decode' else 0
        candidates=[r for r in routes if r['block']==entry['block'] and int(r['layer_occurrence'])==1 and int(r['step'])==step
                    and int(r['useful_flop'])==int(entry['logical_dot_flop']) and (r['K']=='1024')==is_gate and r['N']=='1024']
        if len(candidates)!=1:continue
        r=candidates[0];ops=entry['observed_tensor_ops'];bytes_read=entry['read_bytes']
        matched.append(dict(run=entry['run'],route_run=r['run'],operator=entry['operator'],phase=entry['phase'],block=entry['block'],
                            active_experts=r['active'],routed=r['T'],padded=r['postpad'],tile_m=r['BM'],
                            tile_flop=int(r['tile_flop']),tensor_ops=ops,issued_to_tile=ops/int(r['tile_flop']) if ops is not None else None,
                            distinct_expert_weight_bytes=int(r['unique_weight_bytes']),hbm_read=bytes_read,
                            hbm_to_distinct_weight=bytes_read/int(r['unique_weight_bytes']) if bytes_read is not None else None))
    write('matched_experts.csv',matched)
    write('selected_math_trials.csv',trials)
    write('selected_math.csv',stats(trials,['model','phase','operator'],['scheduled_rows','logical_dot_flop','observed_tensor_ops','ops_per_logical','read_bytes','write_bytes','time_ns']))


if __name__=='__main__':
    main()
