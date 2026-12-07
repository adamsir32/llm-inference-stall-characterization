"""Disjoint device states, concurrent CPU lane, CPU schedstat and profiling perturbation."""
from common import *
from graph_analysis import records

def main():
    atlas=[];schedules=[];steady=[];parts=[]
    for d in sorted(R.iterdir()):
        if not d.is_dir() or not complete(d):continue
        if (d/'steps.csv').exists() and (d/'config.json').exists():
            f=content(d/'config.json')
            if f['kind'] not in ('fixed','forward','cta','ncu'):
                for key,z in grouped(read(d/'steps.csv'),['B','L','rep']).items():
                    sub=[r for r in z if 12<=int(r['step'])<24]
                    if not sub:continue
                    avg=lambda name:sum(int(r[name]) for r in sub)/len(sub)/1e3
                    wall=sum(int(r['end'])-int(r['start']) for r in sub)/len(sub)/1e3
                    steady.append(dict(run=d.name,model=f['family'],mode=f['mode'],kind=f['kind'],B=key[0],L=key[1],block=f['block'],rep=key[2],wall_us=wall))
                    if any(int(r['run_ns']) for r in sub):
                        schedules.append(dict(run=d.name,B=key[0],L=key[1],wall_us=wall,running_us=avg('run_ns'),runqueue_us=avg('runqueue_ns'),other_us=wall-avg('run_ns')-avg('runqueue_ns')))
        if not (d/'nsys.csv.gz').exists() or d.name.startswith('micro_'):continue
        rs=records(d);dev=[r for r in rs if r['kind'] in ('kernel','copy','set','graph')]
        if not dev:continue
        ranges=read(d/'ranges.csv.gz')
        steps=[(int(r['start']),int(r['end']),r['name'],r['thread']) for r in ranges if r['name'].startswith('P2_step_')]
        for lo,hi,key,tid in steps:
            ev=defaultdict(list);ev[lo];ev[hi]
            def add(a,b,k):
                a=max(a,lo);b=min(b,hi)
                if b>a:ev[a].append((k,1));ev[b].append((k,-1))
            for r in dev:
                k=r['kind'] if r['kind']!='copy' else {'1':'H2D','2':'D2H','8':'D2D'}.get(r['name'],'other_copy')
                add(r['start'],r['end'],('dev',k))
            for r in ranges:
                if r['thread']==tid and not r['name'].startswith(('P2_','p2_')):
                    add(int(r['start']),int(r['end']),('cpu',r['name'],int(r['end'])-int(r['start'])))
            for a in rs:
                if a['kind'] not in ('runtime','driver') or str(a['thread'])!=tid:continue
                if any(x in a['name'] for x in ['Memcpy','GraphLaunch','Synchronize','LaunchKernel']):
                    add(a['start'],a['end'],('api',a['name'],a['end']-a['start']))
            pts=sorted(ev);live=Counter();total=0;local=Counter()
            for a,b in zip(pts,pts[1:]):
                for item,delta in ev[a]:live[item]+=delta
                active=[k for k,v in live.items() if v>0]
                ds='+'.join(sorted(k[1] for k in active if k[0]=='dev')) or 'no_activity'
                cp=min((k for k in active if k[0]=='cpu'),key=lambda x:x[2],default=('','unmarked'))[1]
                api=min((k for k in active if k[0]=='api'),key=lambda x:x[2],default=('','no traced launch/sync'))[1]
                local[ds,cp,api]+=b-a;total+=b-a
            assert total==hi-lo
            for (ds,cp,api),ns in local.items():
                atlas.append(dict(run=d.name,step=key,window_ns=total,device=ds,cpu=cp,api=api,ns=ns))
            for ds in sorted({k[0] for k in local}):parts.append(dict(run=d.name,step=key,device=ds,us=sum(ns for k,ns in local.items() if k[0]==ds)/1e3))
    write('control_path_ns.csv.gz',atlas);write('device_step_states.csv',parts);write('schedstat.csv',schedules)
    aggregate('steady_steps',steady,['model','mode','kind','B','L'],['wall_us'])
if __name__=='__main__':main()
