"""Join original published >20-us wave gaps to the two abutting CUDA activities by exact timestamp."""
from common import *
from bisect import bisect_right
import sqlite3
def main():
    requested=read(Path('tables/gaps_over20us.csv.gz'));records=[]
    for file in Path('results').glob('*graph*trace/activity.sqlite.gz'):
        model=file.parent.name.split('_')[0];d=sqlite3.connect(':memory:');d.deserialize(gzip.open(file,'rb').read())
        starts=defaultdict(list);ends=defaultdict(list);apis=defaultdict(list)
        for typ in ['KERNEL','MEMCPY','MEMSET']:
            table='CUPTI_ACTIVITY_KIND_'+typ
            cols=[r[1] for r in d.execute('pragma table_info('+table+')')]
            if not cols:continue
            for a,b,c,n in d.execute('select start,end,correlationId,'+('graphNodeId' if 'graphNodeId' in cols else '0')+' from '+table):
                t=(c,n or 0,typ);starts[a].append(t);ends[b].append(t)
        for typ in ['RUNTIME','DRIVER']:
            table='CUPTI_ACTIVITY_KIND_'+typ
            if d.execute('pragma table_info('+table+')').fetchall():
                for a,b,c,name in d.execute('select start,end,correlationId,value from '+table+' join StringIds on id=nameId'):apis[c].append((a,b,name))
        seen=set()
        for r in requested:
            if r['model']!=model or r['scope']!='wave':continue
            a,b=int(r['start_ns']),int(r['end_ns'])
            if (a,b) in seen:continue
            seen.add((a,b));u=ends[a];v=starts[b];cl='unmatched boundary';before=None;corr0=corr1=gid0=gid1=None
            if len(u)==1 and len(v)==1:
                corr0,n0,_=u[0];corr1,n1,_=v[0];gid0=n0>>32;gid1=n1>>32
                if n0 and n1 and corr0==corr1 and any('GraphLaunch' in x[2] for x in apis[corr1]):cl='within same submitted replay'
                elif n0 and n1:cl='two distinct replays'
                elif n1:cl='entering a replay'
                elif n0:cl='leaving a replay'
                else:cl='outside graph nodes'
                if apis[corr1]:before=max(0,min(b,min(x[0] for x in apis[corr1]))-a)/1000
            records.append(dict(model=model,wave=r['name'],start_ns=a,end_ns=b,us=(b-a)/1000,previous=r['prev'],next=r['following'],classification=cl,previous_corr=corr0,next_corr=corr1,previous_exec=gid0,next_exec=gid1,before_next_api_us=before))
        d.close()
    write('phase1_gap_events.csv.gz',records);summary=[]
    for (m,cl),rs in grouped(records,['model','classification']).items():
        summary.append(dict(model=m,classification=cl,count=len(rs),sum_ms=sum(r['us'] for r in rs)/1000,max_us=max(r['us'] for r in rs),pre_next_api_ms=sum(r['before_next_api_us'] or 0 for r in rs)/1000))
    write('phase1_gap_class.csv',summary)
if __name__=='__main__':main()
