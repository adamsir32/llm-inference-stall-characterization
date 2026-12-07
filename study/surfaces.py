"""Build comparison denominators, whole-Agent partitions and optimistic exposure bounds."""
from common import *
def main():
    pt=read(T/'time_partitions.csv');by=[];agent=[];symbols=[]
    for key,z in group(pt,['model','block','work']).items():
        model,block,work=key;wall=int(z[0]['wave_ns']);ng=sum(int(x['ns']) for x in z if x['family']!='no observed activity')
        for (f,),rows in group(z,['family']).items():
            ns=sum(int(r['ns']) for r in rows)
            by.append(dict(model=model,block=block,work=work,family=f,ms=ns/1e6,pct_window=100*ns/wall,pct_device=100*ns/ng if f!='no observed activity' else None,instant_oracle=wall/(wall-ns) if 0<ns<wall else None))
    write('exposure_blocks.csv',by);write('exposure.csv',stats(by,['model','work','family'],['ms','pct_window','pct_device','instant_oracle']))
    phases=[]
    for key,rows in group(pt,['model','block','work','phase']).items():
        if key[3] not in ('prefill','mixed','decode'):continue
        total=sum(int(r['ns']) for r in rows)
        for row in rows:
            t=int(row['ns'])
            phases.append(dict(zip(['model','block','work','phase'],key),family=row['family'],device_ms=t/1e6,
                               phase_device_ms=total/1e6,share_phase_device=100*t/total if total else None))
    write('phase_family_trials.csv',phases)
    write('phase_family.csv',stats(phases,['model','work','phase','family'],['device_ms','phase_device_ms','share_phase_device']))
    for p in complete('*_trace_*'):
        meta=data(p/'done.json');z=[r for r in pt if r['model']==meta['model'] and int(r['block'])==meta['block'] and r['work'].startswith('agent_')];acc=Counter()
        for r in z:acc[r['family']]+=int(r['ns'])
        tool=read(p/'tools.csv')[0];end=int(tool['end'])-int(tool['start']);tool_ns=int(tool['tool_end'])-int(tool['tool_begin'])
        acc['AST subprocess']=tool_ns;acc['between calls']=end-sum(acc.values())
        assert acc['between calls']>=0 and sum(acc.values())==end
        for f,v in acc.items():agent.append(dict(model=meta['model'],block=meta['block'],family=f,ms=v/1e6,pct_window=100*v/end,tct_ms=end/1e6))
    write('agent_partitions.csv',agent)
    k=read(T/'kernel_inventory.csv.gz')
    for key,z in group(k,['model','work','phase','family','symbol']).items():
        byblock=group(z,['block']);n=[sum(int(x['count']) for x in r) for r in byblock.values()];t=[sum(int(x['device_sum_ns']) for x in r)/1e6 for r in byblock.values()]
        symbols.append(dict(zip(['model','work','phase','family','symbol'],key),blocks=len(n),calls=med(n),ms=med(t)))
    write('symbols.csv.gz',symbols)
    data1=read(T/'requests_by_wave.csv');a=read(T/'agent_trials.csv');arm=group(a,['model','block','rep'])
    contrasts=[]
    for (m,b,i),z in arm.items():
        base=next((x for x in z if x['policy']=='time'),None)
        if not base:continue
        for r in z:
            if r['policy'] not in ('tile32','tile128','cap'):continue
            p=R/f"{m}_{r['policy']}_{b}";q=R/f"{m}_time_{b}"
            def sequences(d):
                return sorted((e['work'],e['input_sha'],e['output_sha']) for e in read(d/'requests.csv') if e['work'].startswith('agent_') and e['rep']==i)
            contrasts.append(dict(model=m,block=b,rep=i,policy=r['policy'],speed=float(base['agent_ms'])/float(r['agent_ms']),same_io=int(sequences(p)==sequences(q) and r['tool_sha']==base['tool_sha'])))
    write('agent_causal.csv',contrasts)
if __name__=='__main__':main()
