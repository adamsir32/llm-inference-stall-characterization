"""Compare observed FA3 tensor ops with a tile model, then compare shipped compute paths."""
import math
import re
from common import *


def padding():
    out=[]
    for row in read(T/'selected_math_trials.csv'):
        if row['phase']!='decode' or not row['operator'].startswith('attention main'):
            continue
        # Take the mainloop tile, not cluster dimensions or the epilogue tile.
        m=re.search(r'tuple<C<(\d+)>, C<(\d+)>, C<(\d+)>>, (\d+), bfloat16_t',row['kernel'])
        if not m:continue
        bm,bn,k,d=map(int,m.groups())
        run=R/row['run'];cfg=data(run/'model.json');hq=cfg['num_attention_heads'];hk=cfg['num_key_value_heads']
        counters=Counter();lengths=[]
        for c in read(run/'calls.csv'):
            if c['work']!='independent':continue
            counts=json.loads(c['counts']);counters.update(counts)
            if int(c['step'])==5:
                if not all(i==1 for i in counts.values()):break
                lengths=[counters[rid] for rid in counts]
                break
        if not lengths:continue
        group_width=hq//hk
        logical=4*hq*d*sum(lengths)
        if logical!=int(row['logical_dot_flop']):raise ValueError('attention logical positions')
        rows_factor=math.ceil(group_width/bm)*bm/group_width
        rounded=sum(math.ceil(l/bn)*bn for l in lengths)
        pred=4*hk*d*math.ceil(group_width/bm)*bm*rounded
        actual=float(row['observed_tensor_ops'])
        out.append(dict(block=row['block'],run=row['run'],contexts=json.dumps(lengths),query_heads=hq,kv_heads=hk,
                        q_per_kv=group_width,tile_m=bm,tile_n=bn,tile_k=k,head_dim=d,query_rounding=rows_factor,
                        context_rounding=rounded/sum(lengths),logical_flop=logical,tile_model_flop=pred,observed_tensor_ops=actual,
                        observed_to_model=actual/pred,observed_to_logical=actual/logical))
    write('attention_padding.csv',out)


def comparisons():
    values={};agents={};trace=[]
    for p in complete('attn_*'):
        meta=data(p/'done.json');name=data(p/'attention_control.json')['arm'];b=meta['block']
        if meta['kind']=='scantrace':
            from ledger import workload,trace as traced
            effective,checks,calls=workload(p,'llama',b)
            assert all(c['extra']==0 for c in checks)
            partitions,inv=traced(p,'llama',b,calls)
            for r in inv:trace.append(dict(arm=name,**r))
            continue
        grouped=group(read(p/'requests.csv'),['work','rep','B','L'])
        for w in read(p/'waves.csv'):
            if w['work']!='independent':continue
            key=tuple(w[k] for k in ('work','rep','B','L'))
            r=sorted(grouped[key],key=lambda v:int(v['index']))
            values[b,name,w['rep'],w['B'],w['L']]=dict(ms=(int(w['end'])-int(w['begin']))/1e6,
                tpot=med([(int(v['last'])-int(v['first']))/1e6/(int(v['tokens'])-1) for v in r]),
                inputs=[v['input_sha'] for v in r],outputs=[v['output_sha'] for v in r])
        for r in read(p/'tools.csv'):
            io=sorted((v['work'],v['input_sha'],v['output_sha']) for v in read(p/'requests.csv') if v['rep']==r['rep'] and v['work'].startswith('agent_'))
            agents[b,name,r['rep']]=dict(ms=(int(r['end'])-int(r['start']))/1e6,io=io,tool=r['tool_sha'])
    pairs=[];agent=[]
    for (b,arm,rep,B,L),v in values.items():
        for ref in (['fa3'] if arm=='fi_tc' else ['fa3','fi_tc'] if arm=='fi_simt' else []):
            base=values.get((b,ref,rep,B,L))
            if base:pairs.append(dict(block=b,arm=arm,reference=ref,rep=rep,B=B,L=L,ms=v['ms'],tpot_ms=v['tpot'],
                speed=base['ms']/v['ms'],tpot_speed=base['tpot']/v['tpot'],same_inputs=int(v['inputs']==base['inputs']),
                equal_outputs=sum(a==c for a,c in zip(v['outputs'],base['outputs']))))
    for (b,arm,rep),v in agents.items():
        for ref in (['fa3'] if arm=='fi_tc' else ['fa3','fi_tc'] if arm=='fi_simt' else []):
            base=agents.get((b,ref,rep))
            if base:agent.append(dict(block=b,arm=arm,reference=ref,rep=rep,speed=base['ms']/v['ms'],same_io=int(v['io']==base['io'] and v['tool']==base['tool'])))
    write('attention_control_trials.csv',pairs)
    write('attention_control.csv',stats([r for r in pairs if r['rep']=='1'],['arm','reference','B','L'],['speed','tpot_speed','ms','tpot_ms','same_inputs','equal_outputs']))
    write('attention_control_agent.csv',agent)
    write('attention_control_symbols.csv.gz',trace)
    local=[]
    for (name,phase,fam),r in group([v for v in trace if v['family'] in ('attention','attention reduction') and v['work']=='independent'],['arm','phase','family']).items():
        calls=sum(int(x['count']) for x in r)
        total=sum(int(x['device_sum_ns']) for x in r)
        local.append(dict(arm=name,phase=phase,family=fam,kernel_calls=calls,sum_us=total/1000,mean_us=total/(1000*calls),trace_processes=1))
    write('attention_control_device.csv',local)


if __name__=='__main__':
    padding()
    comparisons()
