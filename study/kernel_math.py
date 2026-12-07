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
    write('selected_math_trials.csv',trials)
    write('selected_math.csv',stats(trials,['model','phase','operator'],['scheduled_rows','logical_dot_flop','observed_tensor_ops','ops_per_logical','read_bytes','write_bytes','time_ns']))


if __name__=='__main__':
    main()
