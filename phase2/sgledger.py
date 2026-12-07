"""Disjoint SGLang scheduler / GPU tiles for confirmed consecutive decode batches."""
from common import *
from graph_analysis import records

def main():
    ledger=[];totals=[]
    for d in R.glob('sg_granite_decode_*'):
        if not complete(d):continue
        raw=read(d/'sg_hooks.csv')
        anchors=read(d/'anchors.csv')
        offsets=[int(a['cupti'])-(int(a['lo'])+int(a['hi']))//2 for a in anchors]
        offset=round(statistics.median(offsets))
        hooks=[(int(v['start'])+offset,int(v['end'])+offset,v['label'],int(v['depth'])) for v in raw]
        act=[r for r in records(d) if r['kind'] in ('kernel','set','copy')]
        runs=sorted((int(v['step']),int(v['start'])+offset) for v in raw if v['label']=='run_batch')
        for ((step,lo),(_,hi)) in zip(runs,runs[1:]):
            if step==12:continue  # Profiler start explicitly drains the GPU before step 12.
            ev=defaultdict(list);ev[lo];ev[hi]
            for a,b,label,depth in hooks:
                a=max(a,lo);b=min(b,hi)
                if a<b:ev[a].append(((depth,label),1));ev[b].append(((depth,label),-1))
            for r in act:
                a=max(r['start'],lo);b=min(r['end'],hi)
                if a<b:ev[a].append(((-1,r['kind']),1));ev[b].append(((-1,r['kind']),-1))
            pts=sorted(ev);live=Counter();groups=Counter()
            for a,b in zip(pts,pts[1:]):
                for key,delta in ev[a]:live[key]+=delta
                dev='+'.join(sorted(k[1] for k in live if live[k]>0 and k[0]==-1)) or 'no_activity'
                cpu=max((k for k in live if live[k]>0 and k[0]>=0),default=(0,'unmarked'))[1]
                groups[dev,cpu]+=b-a
            assert sum(groups.values())==hi-lo
            for (dev,cpu),ns in groups.items():
                ledger.append(dict(run=d.name,step=step,window_ns=hi-lo,device=dev,cpu=cpu,ns=ns))
            totals.append(dict(run=d.name,step=step,window_us=(hi-lo)/1e3,blank_us=sum(ns for (dev,cpu),ns in groups.items() if dev=='no_activity')/1e3,anchor_offset_range_us=(max(offsets)-min(offsets))/1e3))
    write('sglang_control_ns.csv.gz',ledger);write('sglang_step.csv',totals)
if __name__=='__main__':main()
