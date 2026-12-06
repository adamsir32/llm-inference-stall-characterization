"""Derived causal controls and method-specific distributions. Retain failed token comparisons."""
from summarize import *
import sqlite3,tempfile,shutil
def extras():
    out=[];spec=[];pool=[];host=[];req=[];occ=[]
    for p in Path('results').glob('modern_dma_*/trials.json'):
        if not (p.parent/'done.json').exists():continue
        block=int(p.parent.name.split('_')[-1]);ws=flat(p);gold={w['rep']:w['sha'] for w in ws if w['arm']=='none'}
        for w in ws:
            points=[t for j,n,t in w['pub'] if j==0];gaps=[nr(y-x) for x,y in zip(points,points[1:])]
            out.append(dict(arm=w['arm'],mib=w['mib'],block=block,rep=w['rep'],max_itl=max(gaps),tpot=med(gaps),avg_tpot=sum(gaps)/len(gaps),wave_ms=nr(w['end']-w['start']),copy_ms=sum(w['worker'][1]),same=w['sha']==gold[w['rep']]))
    write(T/'modern_dma_trials.csv',out);stats('modern_dma',out,['arm','mib'],['max_itl','avg_tpot','wave_ms','copy_ms'])
    for p in list(Path('results').glob('verify_*/verify.json'))+list(Path('results').glob('mpverify_*/verify.json')):
        if not (p.parent/'done.json').exists():continue
        c=flat(p.parent/'done.json');c.setdefault('client','inprocess')
        for w in flat(p):
            d=sum(x for x,y in w['drafts']);a=sum(y for x,y in w['drafts'])
            spec.append(dict(**c,rep=w['rep'],case=w['case'],proposed=d,accepted=a,rejected=d-a,steps=len(w['steps']),wall=nr(w['end']-w['start']),outputs=json.dumps(w['outputs'],sort_keys=True)))
    write(T/'spec_trials.csv',spec);stats('spec',spec,['client','case','mode'],['proposed','accepted','rejected','steps','wall'])
    for p in Path('results').glob('pool_*/pool.json'):
        if not (p.parent/'done.json').exists():continue
        cfg=flat(p.parent/'done.json')
        for w in flat(p):
            calls=defaultdict(list);rosters=[];dispatch=[]
            for k,name,s,e,v in w['events']:
                calls[name].append(nr(e-s))
                if name=='schedule':rosters.append(v)
                if name=='dispatch':dispatch.append(v)
            res=dict(**cfg,B=w['B'],rep=w['rep'],wall=nr(w['end']-w['start']),scheduled_tokens=sum(sum(v[0].values()) for v in rosters),preemptions=sum(v[1] for v in rosters),max_waiting=max(v[2] for v in rosters),alloc_calls=len(calls['allocate_slots']),alloc_ms=sum(calls['allocate_slots']),table_ms=sum(calls['commit_block_table']),ttft=med([nr(next(t for r,n,t in w['pub'] if r==j)-w['start']) for j in w['hashes']]),outputs=json.dumps(w['hashes'],sort_keys=True))
            pool.append(res);occ.extend(dict(**cfg,B=w['B'],rep=w['rep'],dispatch=key,count=n) for key,n in Counter(dispatch).items())
    write(T/'pool_trials.csv',pool);write(T/'graph_dispatch.csv',occ)
    stats('pool',pool,['mib','B'],['wall','scheduled_tokens','preemptions','max_waiting','alloc_calls','alloc_ms','table_ms','ttft'])
    spans=groups(read(T/'intervals.csv.gz'),['model','name'])
    for p in Path('results').glob('*_trace/activity.sqlite.gz'):
        model=p.parent.name.split('_')[0]
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/'db';dest.write_bytes(gzip.open(p,'rb').read())
            with sqlite3.connect(dest) as db:
                alltags=list(db.execute("select start,end,text from NVTX_EVENTS where end is not null and (text like 'admit/%' or text like 'step/%') order by start"))
            db.close()
        a=next(x for x in read(T/'alignment.csv') if x['model']==model);offset=int(a['offset_ns'])
        for w in flat(p.parent/'waves.json'):
            key=w['key'];sr=spans[model,'wave/'+key];ph=Counter()
            for row in sr:
                if row['kind']!='no_observed_activity':continue
                l,r=int(row['start_ns']),int(row['end_ns']);remain=r-l
                for s,e,t in alltags:
                    if t!='admit/'+key and not t.startswith('step/'+key+'/'):continue
                    v=max(0,min(r,e)-max(l,s));ph[t.split('/')[0]]+=v;remain-=v
                assert remain>=0;ph['between']+=remain
            host.append(dict(model=model,wave=key,idle_admission_ms=nr(ph['admit']),idle_inside_step_ms=nr(ph['step']),idle_between_calls_ms=nr(ph['between'])))
            for j,arr in w['arr'].items():
                l,r=arr-offset,w['last'][j]-offset
                tally=Counter()
                for x in sr:
                    k=x['kind'];tally[k]+=max(0,min(r,int(x['end_ns']))-max(l,int(x['start_ns'])))
                req.append(dict(model=model,key=key,request=j,ready_to_add_ms=nr(arr-w['begin']),ttft_post_add=nr(w['first'][j]-arr),ttft_since_wave=nr(w['first'][j]-w['begin']),lifetime=nr(r-l),observed_gpu_ms=nr(tally['compute_only']+tally['compute+transfer']+tally['transfer_only']),no_activity_ms=nr(tally['no_observed_activity'])))
    write(T/'no_activity_host_phase.csv',host);write(T/'request_device_ledger.csv',req)
if __name__=='__main__':extras()
