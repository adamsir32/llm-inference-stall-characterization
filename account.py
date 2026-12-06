"""Exclusive host wall attribution, request cohort audits, kernel stall counters and cross-checks."""
from summarize import *
from collections import defaultdict
def main():
    hs=groups(read(T/'host_hooks.csv.gz'),['model','mode','key','step'])
    ledger=[];sums=[]
    for p in sorted(Path('results').glob('*hooks/waves.json')):
        cfg=flat(p.parent/'done.json');model=cfg['model'];mode=cfg['mode']
        for w in flat(p):
            for k,s,e,sch in w['steps']:
                events=hs.get((model,mode,w['key'],str(k)),[])
                tagged=[(max(s,int(r['start_ns'])),min(e,int(r['end_ns'])),r['function']) for r in events]
                bounds=sorted({s,e,*[t for x,y,n in tagged if y>x for t in (x,y)]});one=Counter()
                for a,b in zip(bounds,bounds[1:]):
                    active=[(y-x,n) for x,y,n in tagged if x<=a and y>=b]
                    key=min(active)[1] if active else 'outside_hooks';one[key]+=b-a
                assert sum(one.values())==e-s
                for name,t in one.items():
                    ledger.append(dict(model=model,mode=mode,key=w['key'],step=k,function=name,exclusive_ms=nr(t)))
    write(T/'exclusive_host.csv.gz',ledger)
    for keys,v in groups(ledger,['model','mode','function']).items():
        sums.append(dict(zip(['model','mode','function'],keys),ms=sum(r['exclusive_ms'] for r in v),steps=len(v)))
    write(T/'exclusive_host_summary.csv',sums)
    audits=[]
    for nm,key,col in [('spec_trials',['client','case','rep','block'],'outputs'),('pool_trials',['B','rep','block'],'outputs'),('collision_trials',['rep','block'],'all_sha')]:
        rows=read(T/(nm+'.csv'))
        if nm=='collision_trials':rows=[r for r in rows if r['arm']!='solo']
        for k,v in groups(rows,key).items():audits.append(dict(test=nm,key='|'.join(k),comparisons=len(v),unique_signatures=len(set(r[col] for r in v))))
    write(T/'mechanism_hashes.csv',audits)
    if Path(T/'http_comparisons.csv').exists():
        c=read(T/'http_comparisons.csv')
        write(T/'http_hash_summary.csv',[dict(framework=k[0],model=k[1],case=k[2],matches=sum(int(r['equal']) for r in v),n=len(v)) for k,v in groups(c,['framework','model','case']).items()])
    data=[]
    for p in sorted(Path('results').glob('dma4_*/trials.json')):
        if 'profile' in p.parent.name:continue
        b=int(p.parent.name.split('_')[-1]);ws=flat(p);base={w['rep']:w['sha'] for w in ws if w['arm']=='none'}
        for w in ws:
            pp=[t for j,n,t in w['pub'] if j==0];dt=[nr(v-u) for u,v in zip(pp,pp[1:])]
            data.append(dict(block=b,rep=w['rep'],arm=w['arm'],mib=w['mib'],max_itl=max(dt),avg_itl=st.mean(dt),wave_ms=nr(w['end']-w['start']),copy_ms=sum(w['worker'][1]),matching=w['sha']==base[w['rep']]))
    write(T/'dma4_trials.csv',data);stats('dma4',data,['arm'],['max_itl','avg_itl','wave_ms','copy_ms'])
if __name__=='__main__':main()
