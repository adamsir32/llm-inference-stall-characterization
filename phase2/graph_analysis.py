"""Partition only observed device work. Treat submission, predecessor retirement and admission separately."""
from common import *
def records(path):
    marked=path/'nsys.csv.gz'
    if marked.exists():rs=read(marked)
    elif (path/'activities.csv.gz').exists():rs=read(path/'activities.csv.gz')
    elif (path/'activities.csv').exists():rs=read(path/'activities.csv')
    else:return []
    for r in rs:
        for k in ['start','end','corr','graph','node','thread','stream']:r[k]=int(r[k] or 0)
    return [r for r in rs if r['end']>=r['start'] and r['start']>0]
def logical_id(r,clones):
    n=r['node'];seen=set()
    while n in clones and n not in seen:
        seen.add(n);n=clones[n]
    return n
def explore(p,rows,launches,nodeout,cpuout,kernels):
    act=[r for r in rows if r['kind'] in ('kernel','copy','set','graph')]
    apis=[r for r in rows if r['kind'] in ('runtime','driver')]
    graphapis={r['corr']:r for r in apis if 'GraphLaunch' in r['name'] and 'Host' not in r['name']}
    by=defaultdict(list)
    for r in act:
        if r['corr'] in graphapis and (r['node'] or r['kind']=='graph'):by[r['corr']].append(r)
    seq=sorted(by,key=lambda c:min(v['start'] for v in by[c]))
    if len(seq)<2:return
    ranges=read(p/'ranges.csv.gz') if (p/'ranges.csv.gz').exists() else []
    for r in ranges:r['start']=int(r['start']);r['end']=int(r['end'])
    clones={}
    for fname in ['clones.csv.gz','clone_map.csv','clone_map.csv.gz']:
        if (p/fname).exists():clones.update({int(r['node']):int(r['original']) for r in read(p/fname)})
    preds=defaultdict(list);types={}
    if (p/'nodes.csv').exists():
        types={int(r['node']):int(r['type']) for r in read(p/'nodes.csv')}
        for r in read(p/'edges.csv'):preds[int(r['succ'])].append((int(r['pred']),any(int(r.get(k,0)) for k in ['from_port','to_port','dependency_type'])))
    ordered=sorted(act,key=lambda r:r['start'])
    observed=merge([(r['start'],r['end']) for r in ordered])
    def timeline_bucket(gaps_,sub):
        total=sum(e-a for a,e in gaps_);pre=sum(max(0,min(e,sub['start'])-a) for a,e in gaps_)
        post=sum(max(0,e-max(a,sub['end'])) for a,e in gaps_)
        return pre,total-pre-post,post
    for ix,c in enumerate(seq[:-1]):
        members=by[c];api=graphapis[c];right=min(r['start'] for r in by[seq[ix+1]])
        lo=min(r['start'] for r in members);end=max(r['end'] for r in members);hi=right
        if hi<=lo or end>hi:continue
        blanks=gaps(lo,hi,observed);inner=gaps(lo,end,observed);outer=gaps(end,hi,observed)
        pre,during,post=timeline_bucket(outer,graphapis[seq[ix+1]])
        # Intervals between graph replays may also contain independently submitted kernels.
        # Classify each blank against the FIRST next activity, not merely the next model replay.
        causal=Counter();observed_api={r['corr']:r for r in apis}
        for a,b in blanks:
            nxt=next((r for r in ordered if r['start']>=b),None)
            ap=observed_api.get(nxt['corr']) if nxt else None
            if ap:
                x,y,z=timeline_bucket([(a,b)],ap);causal['pre']+=x;causal['in']+=y;causal['post']+=z
            else:causal['unknown']+=b-a
        desc={logical_id(r,clones):r for r in members if r['node']}
        validated=[];matching=sum(n in types for n in desc)
        def ancestors(n,seen):
            if n in seen:return None,'cycle'
            if n in desc:return desc[n]['end'],'activity'
            if types.get(n)!=5 or not preds[n]:return None,'unobserved predecessor'
            v=[]
            for prev,special in preds[n]:
                t,why=ancestors(prev,seen|{n})
                if special or t is None:return None,'unobserved or nondefault edge'
                v.append(t)
            return max(v),'empty node'
        for n,r in desc.items():
            if n not in types:continue
            parents=preds[n];reason='default';tt=[]
            if not parents:reason='root/stream prerequisites'
            for par,special in parents:
                if special:reason='programmatic or nondefault edge';break
                t,why=ancestors(par,{n})
                if t is None:reason=why;break
                tt.append(t)
            parent_end=max(tt) if tt and reason=='default' else None
            ready=max(api['end'],parent_end) if parent_end is not None else None
            if ready is not None:
                if parent_end>r['start']:reason='ordinary edge timestamp inversion'
                elif api['end']>r['start']:reason='child began before host API returned'
                else:validated.append((ready,r['start']))
            nodeout.append(dict(run=p.name,corr=c,graph=r['graph'],node=r['node'],template_node=n,kernel=r['name'],submitted_start=api['start'],submitted_end=api['end'],predecessor_end=parent_end if parent_end is not None else '',start=r['start'],end=r['end'],dependency_class=reason,wait_after_witness_us=(r['start']-ready)/1e3 if reason=='default' and ready is not None else '',predecessors=len(parents)))
        vu=merge(validated);attested=sum(overlap(vu,l,h) for l,h in inner)
        launches.append(dict(run=p.name,corr=c,ordinal=ix,graph_ids='|'.join(map(str,sorted({r['graph'] for r in members}))),first=lo,last=end,successor_first=hi,window_us=(hi-lo)/1e3,graph_hull_us=(end-lo)/1e3,inner_blank_us=sum(y-x for x,y in inner)/1e3,outer_blank_us=sum(y-x for x,y in outer)/1e3,blank_us=sum(y-x for x,y in blanks)/1e3,pre_next_submit_us=causal['pre']/1e3,in_next_api_us=causal['in']/1e3,post_next_submit_us=causal['post']/1e3,unmatched_us=causal['unknown']/1e3,known_ready_global_blank_us=attested/1e3,nodes=len(desc),topology_matched=matching,max_inner_us=max((y-x for x,y in inner),default=0)/1e3,max_outer_us=max((y-x for x,y in outer),default=0)/1e3))
        for margin in (256,1000):
            robust=merge([(a+margin,b-margin) for a,b in validated if b-a>2*margin])
            launches[-1]['ready_trim_'+str(margin)+'ns_us']=sum(overlap(robust,a+margin,b-margin) for a,b in inner if b-a>2*margin)/1e3
        for r in ordered:
            if r['kind']!='kernel' or r['start']<lo or r['end']>hi:continue
            kernels.append(dict(run=p.name,step=ix,kernel=r['name'],duration_us=(r['end']-r['start'])/1e3,in_graph=int(bool(r['node']))))
        # Sweeping CPU NVTX phases only partitions blank on this main-thread view.
        for l,h in blanks:
            relevant=[v for v in ranges if not v['name'].startswith(('P2_','p2_replay_')) and v['start']<h and v['end']>l]
            cut=sorted({l,h,*[t for v in relevant for t in [max(l,v['start']),min(h,v['end'])]]})
            for a,b in zip(cut,cut[1:]):
                covered=[v for v in relevant if v['start']<=a and v['end']>=b]
                tids={v['thread'] for v in covered}
                phase='multi_thread_overlap' if len(tids)>1 else min(covered,key=lambda v:v['end']-v['start'])['name'] if covered else 'unmarked'
                cpuout.append(dict(run=p.name,corr=c,start=a,end=b,host_phase=phase,us=(b-a)/1e3))
def micros():
    vals=[];detail=[]
    for d in R.glob('micro_*'):
        if not complete(d):continue
        _,mode,mark,block=d.name.split('_')
        cells=read(d/'timing.csv');cases={r['case_id']:r for r in cells}
        for r in cells:vals.append(dict(mode=mode,block=int(block),**r))
        if mark=='1':
            meta={(r['case_id'],r['ordinal']):r for r in read(d/'topology.csv')}
            for (case,rep),ms in grouped(read(d/'marks.csv'),['case_id','rep']).items():
                m={r['ordinal']:r for r in ms};allmarks=merge([(int(r['first_ns']),int(r['last_ns'])) for r in ms])
                idle=gaps(allmarks[0][0],allmarks[-1][1],allmarks);ready=[]
                for ordinal,r in m.items():
                    parents=[str(x) for x in [int(meta[case,ordinal]['p']),int(meta[case,ordinal]['q'])] if x>0]
                    if not parents or any(x not in m for x in parents):continue
                    a=max(int(m[x]['last_ns']) for x in parents);b=int(r['first_ns'])
                    if b>=a:ready.append((a,b))
                union=merge(ready);v=cases[case]
                detail.append(dict(shape=v['shape'],nodes=v['nodes'],grid=v['grid'],rounds=v['rounds'],block=int(block),rep=rep,nonexecuting_body_us=sum(y-x for x,y in idle)/1e3,body_ready_union_us=sum(overlap(union,x,y) for x,y in idle)/1e3,matched_edges=len(ready),mark_scope='CTA body bounds; copy nodes unmarked'))
    aggregate('micro',vals,['shape','nodes','grid','rounds','mode','stamps'],['device_us','submit_us']);aggregate('micro_body',detail,['shape','nodes','grid','rounds'],['nonexecuting_body_us','body_ready_union_us'])
def main():
    launches=[];nodes=[];cpu=[];kernels=[]
    for d in sorted(R.iterdir()):
        if not d.is_dir() or not complete(d) or d.name.startswith(('micro_','restore_')):continue
        rows=records(d)
        if rows:explore(d,rows,launches,nodes,cpu,kernels)
    write('replays.csv',launches);write('node_readiness.csv.gz',nodes);write('host_at_global_blank.csv.gz',cpu)
    costs=[]
    for (run,kind),rs in grouped(kernels,['run','kernel']).items():costs.append(dict(run=run,kernel=kind,count=len(rs),sum_us=sum(r['duration_us'] for r in rs),median_us=statistics.median(r['duration_us'] for r in rs)))
    write('hot_kernels.csv',sorted(costs,key=lambda r:(r['run'],-r['sum_us'])))
    profiles=[]
    for (run,),z in grouped(launches,['run']).items():
        row=dict(run=run,replays=len(z))
        for k in ['window_us','graph_hull_us','inner_blank_us','outer_blank_us','blank_us','pre_next_submit_us','in_next_api_us','post_next_submit_us','unmatched_us','known_ready_global_blank_us']:
            row[k]=statistics.mean(x[k] for x in z)
        row['blank_pct']=100*row['blank_us']/row['window_us'];row['max_internal_gap_us']=max(x['max_inner_us'] for x in z);row['mapped_nodes']=sum(x['topology_matched'] for x in z)
        row['granularity']='node' if any(x['nodes'] for x in z) else 'whole graph'
        if row['granularity']=='whole graph':
            for field in ['inner_blank_us','max_internal_gap_us','known_ready_global_blank_us']:row[field]=None
            row['blank_definition']='observable outside graph only (lower bound)'
        else:
            row['blank_definition']='no observed kernel/copy/set'
            if not row['mapped_nodes']:row['known_ready_global_blank_us']=None
        for margin in (256,1000):
            k='ready_trim_'+str(margin)+'ns_us'
            row[k]=statistics.mean(x[k] for x in z) if row['mapped_nodes'] else None
        profiles.append(row)
    write('graph_bounds.csv',profiles);micros()
if __name__=='__main__':main()
