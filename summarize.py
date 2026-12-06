"""Distributions at request, wave, host-thread, DMA and kernel scope. Times in ms unless stated."""
import csv,gzip,json,math,statistics as st,sys
from collections import defaultdict,Counter
from pathlib import Path
from ledger import T,write,flat
med=st.median
def read(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p,'rt',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def groups(rows,keys):
    g=defaultdict(list)
    for r in rows:g[tuple(r[k] for k in keys)].append(r)
    return g
def stats(name,rows,keys,ms):
    out=[]
    for k,rs in sorted(groups(rows,keys).items()):
        d=dict(zip(keys,k),n=len(rs))
        for m in ms:
            vals=[float(r[m]) for r in rs if r.get(m) is not None]
            if not vals:continue
            d[m]=med(vals)
            bs=[med([float(y[m]) for y in vs if y.get(m) is not None]) for vs in groups([r for r in rs if r.get(m) is not None],['block']).values()] if 'block' in rs[0] else []
            if bs:d[m+'_block_lo']=min(bs);d[m+'_block_hi']=max(bs)
        out.append(d)
    if out:
        fields=list(dict.fromkeys(k for r in out for k in r));write(T/(name+'.csv'),[{k:r.get(k,'') for k in fields} for r in out])
    return out
def nr(d):return d/1e6
def reqs():
    req=[];waves=[];hooks=[];steps=[];agents=[];spec=[];checks=[];hashes={}
    for p in sorted(Path('results').glob('*/waves.json')):
        if not (p.parent/'done.json').exists():continue
        cfg=flat(p.parent/'done.json');wave_list=flat(p);probe=cfg['probe'];model=cfg['model'];mode=cfg['mode'];block=cfg['block']
        for w in wave_list:
            case=w['case'];key=w['key'];rep=w['rep'];common=dict(model=model,mode=mode,probe=probe,block=block,case=case,rep=rep,key=key)
            if 'tool_ns' in w:
                n=next(x for x in wave_list if x['key']==key+'-next')
                agents.append(dict(**common,tct_ms=nr(n['end']-w['begin']),tool_ms=nr(w['tool_ns'][1]-w['tool_ns'][0]),feedback_ms=nr(n['begin']-w['end']),verified=w.get('tool_result')=='3 factorization unit tests passed'))
            if key.endswith('next'):common['case']+='_next'
            for j,arr in w['arr'].items():
                pubs=[(k,t,n) for rid,k,t,n in w['pub'] if str(rid)==j];first=pubs[0];last=pubs[-1]
                deltas=[nr(y[1]-x[1]) for x,y in zip(pubs,pubs[1:]) if y[2]-x[2]==1]
                all_gaps=[nr(y[1]-x[1]) for x,y in zip(pubs,pubs[1:])]
                req.append(dict(**common,row=j,tokens=last[2],bursts=len(pubs),ttft=nr(first[1]-arr),tpot=nr(last[1]-first[1])/max(1,last[2]-first[2]),ttlt=nr(last[1]-arr),max_publish_gap=max(all_gaps,default=0),one_token_itl=med(deltas) if deltas else None,sha=w['hashes'][j]))
                if probe=='plain':hashes[model,mode,case,key,j,block]=w['hashes'][j]
            waves.append(dict(**common,b=w['B'],wall=nr(w['end']-w['begin']),tokens_s=sum(w['tokens'].values())*1e9/(w['end']-w['begin']),step_count=len(w['steps'])))
            if probe=='hooks':
                for k,s,e,ss in w['steps']:
                    steps.append(dict(**common,step=k,wall=nr(e-s),thread_run=nr(ss[0]),runqueue=nr(ss[1]),other_wait=nr(e-s-ss[0]-ss[1])))
        if (p.parent/'events.json').exists():
            for tag,k,name,s,e,extra in flat(p.parent/'events.json'):
                hooks.append(dict(model=model,mode=mode,block=block,key=tag,step=k,function=name,start_ns=s,end_ns=e,us=(e-s)/1000))
                if name=='schedule':
                    spec.append(dict(model=model,mode=mode,key=tag,step=k,scheduled=sum(extra['tokens'].values()),draft_proposed=sum(extra['draft'].values()),preempted=extra['preempted'],roster=json.dumps(extra['tokens'])))
    for (model,mode,case,key,j,b),sha in hashes.items():
        if mode=='graph':continue
        gold=hashes.get((model,'graph',case,key,j,b))
        if gold:checks.append(dict(model=model,mode=mode,case=case,key=key,row=j,block=b,equal=int(sha==gold)))
    write(T/'requests.csv.gz',req);write(T/'waves.csv',waves);write(T/'host_steps.csv.gz',steps);write(T/'host_hooks.csv.gz',hooks);write(T/'schedule.csv.gz',spec);write(T/'agent_tasks.csv',agents);write(T/'output_comparisons.csv',checks)
    stats('engine_requests',[r for r in req if r['probe']=='plain'],['model','mode','case'],['ttft','tpot','ttlt','max_publish_gap','one_token_itl'])
    stats('engine_waves',[r for r in waves if r['probe']=='plain'],['model','mode','case'],['wall','tokens_s','step_count'])
    stats('agent_summary',[r for r in agents if r['probe']=='plain'],['model','mode','case'],['tct_ms','tool_ms','feedback_ms'])
    stats('hook_summary',hooks,['model','mode','function'],['us'])
    gr=[]
    for r in req:
        if r['probe']=='plain' and r['mode']=='graph' and r['case'] in ['complex','json','grammar_control']:
            gr.append(dict(r,role='target' if r['row']=='0' else 'peer',reuse='first' if r['rep']==0 else 'repeat'))
    stats('grammar_engine',gr,['model','case','role','reuse'],['ttft','max_publish_gap'])
def http():
    req=[];waves=[];pairs=[]
    for p in sorted(Path('results').glob('*/http.json')):
        done=p.parent/'done.json'
        if not done.exists() or 'profile' in p.parent.name:continue
        cfg=flat(done);arr=flat(p);hashes={}
        for w in arr:
            study='cold' if 'cold' in p.parent.name else 'standard'
            common=dict(framework=cfg['framework'],model=cfg['family'],study=study,block=cfg['block'],rep=w['rep'],case=w['case'])
            waves.append(dict(**common,wave_ms=nr(w['text_end']-w['start']),join_ms=nr(w['join']-w['start']),tokens_s=sum(x['count'] for x in w['requests'])*1e9/(w['text_end']-w['start'])))
            for r in w['requests']:
                pts=r['pub'];gaps=[nr(y-x) for x,y in zip(pts,pts[1:])]
                req.append(dict(**common,row=r['j'],role='target' if r['j']==0 else 'peer',tokens=r['count'],chunks=len(pts),ttft=nr(r['first']-r['arrival']),tpot=nr(r['last']-r['first'])/(r['count']-1),max_chunk_gap=max(gaps,default=0),sha=r['hash']))
                hashes[w['case'],w['rep'],r['j']]=r['hash']
        for (case,rep,j),h in hashes.items():
            ref='cold_schema' if case=='warm_schema' else 'burst'
            if case!=ref and (ref,rep,j) in hashes:
                pairs.append(dict(framework=cfg['framework'],model=cfg['family'],block=cfg['block'],case=case,rep=rep,row=j,reference=ref,equal=int(h==hashes[ref,rep,j])))
    write(T/'http_requests.csv.gz',req);write(T/'http_waves.csv',waves);write(T/'http_comparisons.csv',pairs)
    stats('serving_requests',req,['framework','model','study','case','role'],['ttft','tpot','max_chunk_gap','chunks'])
    stats('serving_waves',waves,['framework','model','study','case'],['wave_ms','join_ms','tokens_s'])
def mechanism():
    dma=[];notify=[];coll=[];ctas=[];counters=[]
    for p in Path('results').glob('dma_*/dma.csv'):
        for r in read(p):dma.append(dict(r,critical_end=float(r['critical_end_ms']),bulk_ms=float(r['bulk_end_ms'])-float(r['bulk_start_ms'])))
    stats('dma',dma,['mib','order'],['critical_end','bulk_ms'])
    for p in Path('results').glob('restore_*/notification.csv'):
        times=read(p);correct=read(p.parent/'correctness.csv')
        cs={(r['rep'],r['L'],r['method']):r for r in correct}
        for r in times:
            x=cs[r['rep'],r['L'],r['method']];o,n,a=[int(r[k]) for k in ['observed','notified','admitted']]
            notify.append(dict(**r,block=int(p.parent.name.split('_')[1]),notified_minus_observed=nr(n-o) if o and n else None,admission_after_notice=nr(a-n) if a and n else None,donor_mismatch=int(x['donor_token_mismatches']),peer_mismatch=int(x['online_token_mismatches'])))
    write(T/'completion_observations.csv',notify);stats('completion',notify,['L','method'],['notified_minus_observed','admission_after_notice','donor_mismatch','peer_mismatch'])
    for p in Path('results').glob('collision_*/collision.json'):
        if not (p.parent/'done.json').exists():continue
        cfg=flat(p.parent/'done.json')
        for w in flat(p):
            pts=[x[3] for x in w['pub'] if x[1]=='live'];new=[nr(next(v[3] for v in w['pub'] if v[1]==k)-a) for k,a in w['arr'].items() if k!='live']
            coll.append(dict(**cfg,arm=w['arm'],rep=w['rep'],wall=nr(w['end']-w['start']),critical_max_itl=max(nr(y-x) for x,y in zip(pts,pts[1:])),new_ttft=med(new) if new else None,critical_sha=w['hashes']['live'],all_sha=json.dumps(w['hashes'],sort_keys=True)))
    write(T/'collision_trials.csv',coll);stats('collision',coll,['quota','arm'],['wall','critical_max_itl','new_ttft'])
    if Path('reference/cta/cta.csv.gz').exists():
        for key,rs in groups(read('reference/cta/cta.csv.gz'),['op','case','mode','rep']).items():
            spans=defaultdict(list)
            for r in rs:spans[int(r['sm'])].append((int(r['begin_ns']),int(r['tile_stored_ns'])))
            lo=min(s for v in spans.values() for s,e in v);hi=max(e for v in spans.values() for s,e in v)
            if hi<=lo:continue
            busy=0
            for v in spans.values():
                end=-1
                for s,e in sorted(v):busy+=max(0,e-max(s,end));end=max(e,end)
            last=sorted(max(e for s,e in v) for v in spans.values())
            ctas.append(dict(zip(['op','case','mode','rep'],key),ctas=len(rs),reporting_sms=len(spans),span_us=(hi-lo)/1e3,median_sm_last_to_last_us=(hi-med(last))/1e3,uncovered_sm_pct=100*(1-busy/(114*(hi-lo)))))
    write(T/'cta_ledger.csv',ctas)
    for p in Path('results/ncu').glob('*.csv'):
        lines=p.read_text(errors='replace').splitlines();start=next((i for i,l in enumerate(lines) if l.startswith('"ID"')),None)
        if start is None:continue
        for r in csv.DictReader(lines[start:]):
            if r['ID'].isdigit():
                counters.append(dict(file=p.name,kernel=r['Kernel Name'][:200],**{k:r[k] for k in r if k.startswith(('sm__','smsp__','dram__throughput','gpu__time','launch__waves','launch__registers','launch__shared_mem_per_block_allocated'))}))
    if counters:
        keys=list(dict.fromkeys(k for r in counters for k in r));write(T/'warp.csv',[{k:r.get(k,'') for k in keys} for r in counters])
if __name__=='__main__':reqs();http();mechanism()
