"""Partition CUPTI activity into disjoint intervals in each NVTX demand window."""
import bisect,csv,gzip,json,sqlite3,tempfile,shutil
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
T=Path('tables');T.mkdir(exist_ok=True)
def write(path,rows):
    if not rows:return
    p=Path(path);p.parent.mkdir(exist_ok=True,parents=True)
    op=gzip.open if p.suffix=='.gz' else open
    with op(p,'wt',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def flat(x):return json.loads(Path(x).read_text())
def group(name):
    if 'cache' in name or 'paged' in name:return 'kv/cache'
    if 'moe' in name or 'expert' in name:return 'moe'
    if 'nvjet' in name or 'gemm' in name or 'cutlass' in name:return 'gemm'
    if 'flash' in name or 'attn' in name:return 'attention'
    if 'sample' in name or 'argmax' in name or 'reduce' in name:return 'selection/reduction'
    if 'triton' in name:return 'triton/elementwise'
    return name[:55]
def intervals(events):
    counts=Counter();prior=None
    for t,changes in sorted(events.items()):
        kinds=tuple(sorted(k for k,n in counts.items() if n))
        if prior is not None and t>prior:yield prior,t,kinds
        counts.update(changes);prior=t
def scan(db,folder):
    c=sqlite3.connect(db);model=folder.name.split('_')[0]
    tables={x[0] for x in c.execute("select name from sqlite_master where type='table'")}
    strings=dict(c.execute('select id,value from StringIds'))
    gpu=[]
    for t,kind in [('KERNEL','kernel'),('MEMCPY','copy'),('MEMSET','memset')]:
        full='CUPTI_ACTIVITY_KIND_'+t
        if full not in tables:continue
        label='shortName' if t=='KERNEL' else ('copyKind' if t=='MEMCPY' else 'bytes')
        for s,e,k,pid,i in c.execute(f'select start,end,{label},globalPid,correlationId from {full}'):
            if e>s:gpu.append((s,e,kind,strings.get(k,kind) if t=='KERNEL' else kind+'_'+str(k),pid,i))
    gpu.sort();starts=[x[0] for x in gpu];ends=[];last=0
    for x in gpu:last=max(last,x[1]);ends.append(last)
    rt={};sync=[]
    for s,e,k,tid,i in c.execute('select start,end,nameId,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME'):
        name=strings.get(k,'?');rt[tid&~0xffffff,i]=(s,e,name)
        if 'Synchronize' in name:sync.append((s,e,name))
    tags=list(c.execute("select start,end,text from NVTX_EVENTS where end is not null and (text like 'wave/%' or text like 'tool/%' or text like 'step/%') order by start"))
    maps={r['key']:r for r in flat(folder/'waves.json')};offsets=[]
    for s,e,text in tags:
        if text.startswith('step/'):
            _,key,j=text.split('/');step=maps[key]['steps'][int(j)]
            offsets.append((step[1]+step[2]-s-e)//2)
    offset=int(median(offsets));align=[abs(x-offset) for x in offsets];ranges=[];gaprows=[];roll=[];metrics=[]
    cnts=dict(c.execute('select metricId,metricName from TARGET_INFO_GPU_METRICS'))
    series=defaultdict(list)
    for ts,idx,val in c.execute('select timestamp,metricId,value from GPU_METRICS order by timestamp'):series[idx].append((ts,val))
    for lo,hi,tag in tags:
        ix=bisect.bisect_right(ends,lo);stop=bisect.bisect_left(starts,hi);work=gpu[ix:stop]
        ev=defaultdict(Counter);ev[lo];ev[hi];cnt=Counter()
        for s,e,kind,n,pid,i in work:
            x=max(s,lo);y=min(e,hi)
            if y>x:ev[x][kind]+=1;ev[y][kind]-=1;cnt[kind]+=1
        for s,e,n in sync:
            if e>lo and s<hi:ev[max(s,lo)]['sync']+=1;ev[min(e,hi)]['sync']-=1
        by=Counter();spans=[];sync_time=0;sync_idle=0
        for left,right,states in intervals(ev):
            k='kernel' in states;dma='copy' in states or 'memset' in states
            label='compute+transfer' if k and dma else 'compute_only' if k else 'transfer_only' if dma else 'no_observed_activity'
            by[label]+=right-left
            if 'sync' in states:
                sync_time+=right-left
                if not(k or dma):sync_idle+=right-left
            if spans and spans[-1][2]==label:spans[-1][1]=right
            else:spans.append([left,right,label])
        assert sum(by.values())==hi-lo
        key=dict(model=model,scope=tag.split('/')[0],name=tag)
        roll.append(dict(**key,start_ns=lo,end_ns=hi,wall_ms=(hi-lo)/1e6,**{k:by[k]/1e6 for k in ('compute_only','compute+transfer','transfer_only','no_observed_activity')},sync_wall_ms=sync_time/1e6,sync_during_no_activity_ms=sync_idle/1e6,kernels=cnt['kernel'],copies=cnt['copy']))
        if key['scope']=='step':continue
        for l,r,k in spans:
            ranges.append(dict(**key,start_ns=l,end_ns=r,kind=k))
            if k!='no_observed_activity' or r-l<20000:continue
            ai=bisect.bisect_left(starts,r);previous=gpu[ai-1] if ai else None;nxt=gpu[ai] if ai<len(gpu) and starts[ai]<hi else None
            # Previous operation is selected by its end, including overlapping streams.
            tail=bisect.bisect_right(ends,l)
            if tail:
                end=ends[tail-1];j=bisect.bisect_left(ends,end);previous=gpu[j]
            else:previous=None
            api=rt.get((nxt[4],nxt[5])) if nxt else None
            lower=max(0,min(r,api[0])-l) if api else 0
            gaprows.append(dict(**key,start_ns=l,end_ns=r,us=(r-l)/1e3,prev=group(previous[3]) if previous else 'boundary',following=group(nxt[3]) if nxt else 'boundary',api=api[2] if api else 'Unknown',before_linked_api_us=lower/1e3))
        for idx,seq in series.items():
            samples=[v for ts,v in seq if lo<=ts<hi]
            if samples:metrics.append(dict(**key,metric=cnts[idx],samples=len(samples),average=sum(samples)/len(samples)))
    c.close()
    return roll,ranges,gaprows,metrics,dict(model=model,matched_steps=len(offsets),offset_ns=offset,median_abs_error_ns=median(align),max_abs_error_ns=max(align))
def main():
    led=[];ranges=[];gaps=[];metrics=[];alignment=[]
    for path in sorted(Path('results').glob('*_trace/activity.sqlite.gz')):
        with tempfile.TemporaryDirectory() as d:
            dst=Path(d)/'trace.sqlite'
            with gzip.open(path,'rb') as s,dst.open('wb') as f:shutil.copyfileobj(s,f)
            a,b,c,e,h=scan(dst,path.parent)
            led+=a;ranges+=b;gaps+=c;metrics+=e;alignment.append(h)
    write(T/'device_ledger.csv',led);write(T/'intervals.csv.gz',ranges);write(T/'gaps_over20us.csv.gz',gaps);write(T/'gpu_samples.csv',metrics);write(T/'alignment.csv',alignment)
    sums=defaultdict(list)
    for x in gaps:
        if x['scope']=='wave':sums[x['model'],x['prev'],x['following'],x['api']].append(x)
    write(T/'gap_families.csv',sorted([dict(model=k[0],previous=k[1],following=k[2],linked_api=k[3],count=len(v),sum_ms=sum(x['us'] for x in v)/1000,max_us=max(x['us'] for x in v),before_linked_api_ms=sum(x['before_linked_api_us'] for x in v)/1000) for k,v in sums.items()],key=lambda z:-z['sum_ms']))
if __name__=='__main__':main()
