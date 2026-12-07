"""Analyze equal-work direct and serving trials, CPU lane accounting and phase-1 service boundaries."""
from common import *

def main():
    reqs=[];frozen=[];control=[];hashes=[];normal={};wavehash={}
    for p in sorted(R.iterdir()):
        if not p.is_dir() or not complete(p):continue
        if (p/'config.json').exists() and (p/'requests.csv').exists():
            cfg=content(p/'config.json');fam,mode,kind,b=[cfg[k] for k in ('family','mode','kind','block')]
            for k,rs in grouped(read(p/'requests.csv'),['B','L','rep']).items():
                B,L,rep=map(int,k);n=int(rs[0]['tokens'])
                shell=dict(framework='vllm',interface='engine',model=fam,mode=mode,kind=kind,B=B,L=L,block=b,rep=rep,n=n)
                first=min(int(r['start']) for r in rs);end=max(int(r['last']) for r in rs)
                tpot=statistics.median((int(r['last'])-int(r['first']))/(n-1)/1e6 for r in rs)
                itl=[(t2-t1)/1e6/(n2-n1) for r in rs for (n1,t1),(n2,t2) in zip(json.loads(r['pub']),json.loads(r['pub'])[1:]) if n2>n1]
                reqs.append(dict(shell,tct_ms=(end-first)/1e6,tpot_ms=tpot if mode!='final' else None,ttft_ms=statistics.median((int(r['first'])-first)/1e6 for r in rs) if mode!='final' else None,tok_s=B*n*1e9/(end-first),itl_median_ms=statistics.median(itl) if itl else None))
                if kind in ('normal','check') and mode=='native':
                    normal[fam,B,L,n,b,rep]={r['rid']:r['sha'] for r in rs}
                wavehash[p.name,B,L,n,b,rep]=(fam,{r['rid']:r['sha'] for r in rs})
            for fn,key in [('frozen.csv','replay'),('forward.csv','forward')]:
                if (p/fn).exists():
                    for r in read(p/fn):frozen.append(dict(model=fam,B=r['B'],L=r['L'],scope=r.get('variant','replay_only'),block=b,ms=r['ms'],relative_error=r.get('relative_error','')))
            if (p/'hooks.csv').exists():
                for (s,tid),events in grouped(read(p/'hooks.csv'),['step','thread']).items():
                    spans=[(int(r['start']),int(r['end']),int(r['depth']),r['label']) for r in events]
                    points=sorted({v for a,e,_,_ in spans for v in (a,e)})
                    costs=Counter()
                    for l,h in zip(points,points[1:]):
                        labels=[(depth,tag) for a,e,depth,tag in spans if a<=l and h<=e]
                        if labels:costs[max(labels)[1]]+=h-l
                    for tag,duration in costs.items():control.append(dict(model=fam,kind=kind,step=s,thread=tid,label=tag,exclusive_us=duration/1e3,block=b))
        if (p/'http.csv').exists() or (p/'direct.csv').exists():
            http=(p/'http.csv').exists();parts=p.name.split('_')
            if http:_,fw,fam,b=parts;mode='native';kind='normal'
            else:_,fam,kind,b=parts;fw='sglang';mode='sync' if kind=='sync' else 'native';kind='normal' if kind=='sync' else kind
            for (B,L,rep),rs in grouped(read(p/('http.csv' if http else 'direct.csv')),['B','L','rep']).items():
                n=int(rs[0]['count' if http else 'tokens']);start=min(int(r['start']) for r in rs);end=max(int(r['last' if http else 'end']) for r in rs)
                data=dict(framework=fw,interface='HTTP' if http else 'engine',model=fam,mode=mode,kind=kind,B=int(B),L=int(L),rep=int(rep),block=int(b),n=n,tct_ms=(end-start)/1e6,tok_s=int(B)*n*1e9/(end-start))
                if http:data.update(ttft_ms=statistics.median((int(r['first'])-int(r['start']))/1e6 for r in rs),tpot_ms=statistics.median((int(r['last'])-int(r['first']))/1e6/(n-1) for r in rs))
                reqs.append(data);wavehash[p.name,int(B),int(L),n,int(b),int(rep)]=(fam,{r['rid']:r['id_sha'] for r in rs if r['id_sha']})
    for (name,B,L,n,b,rep),(fam,h) in wavehash.items():
        gold=normal.get((fam,B,L,n,b,rep))
        if gold is not None:hashes.append(dict(run=name,B=B,L=L,n=n,block=b,rep=rep,comparable=len(h),equal=sum(v==gold.get(k) for k,v in h.items())))
    write('output_checks.csv',hashes);write('waves.csv',reqs);aggregate('performance',reqs,['framework','interface','model','mode','kind','B','L','n'],['tct_ms','ttft_ms','tpot_ms','tok_s','itl_median_ms'])
    aggregate('fixed',frozen,['model','B','L','scope'],['ms','relative_error']);write('cpu_step_exclusive.csv.gz',control)
    aggregate('cpu_exclusive',control,['model','kind','label'],['exclusive_us'])
    stage1=[]
    for path in sorted(Path('results').glob('*/kineto.csv.gz')):
        d=content(path.parent/'done.json');wave=content(path.parent/'http.json')[0];lo=wave['start'];hi=wave['text_end']
        rs=read(path);dev=[r for r in rs if r['category'] in ('gpu_memcpy','gpu_memset','kernel') and int(r['mono_end_ns'])>lo and int(r['mono_start_ns'])<hi]
        spans=merge([(max(lo,int(r['mono_start_ns'])),min(hi,int(r['mono_end_ns']))) for r in dev]);idle=gaps(lo,hi,spans)
        api={(r['pid'],r['correlation']):r for r in rs if r['category'] in ('cuda_runtime','cuda_driver') and 'GraphLaunch' in r['name']}
        # Correlation IDs are process local. Kineto gives device lanes a distinct pseudo-PID.
        per=grouped([r for r in rs if r['category'] in ('cuda_runtime','cuda_driver') and 'GraphLaunch' in r['name']],['file','correlation'])
        linked=defaultdict(list)
        for r in dev:
            if (r['file'],r['correlation']) in per:linked[r['file'],r['correlation']].append((int(r['mono_start_ns']),int(r['mono_end_ns'])))
        hull=merge([(min(x for x,_ in ev),max(y for _,y in ev)) for ev in linked.values()])
        dur=hi-lo;pre=spans[0][0]-lo;post=hi-spans[-1][1];inner=sum(overlap(hull,x,y) for x,y in idle)
        stage1.append(dict(framework=d['framework'],model=d['family'],window_ms=dur/1e6,total_blank_ms=sum(y-x for x,y in idle)/1e6,before_first_ms=pre/1e6,after_last_ms=post/1e6,in_graph_hull_ms=inner/1e6,between_activities_outside_hulls_ms=(sum(y-x for x,y in idle)-pre-post-inner)/1e6,matched_graph_submissions=len(linked)))
    write('phase1_reaudit.csv',stage1)
if __name__=='__main__':main()
