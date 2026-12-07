"""Validate temporal ordering of the captured default and programmatic dependency edges."""
from common import *
from graph_analysis import logical_id,records

def main():
    all_edges=[]; summaries=[]
    for p in sorted(R.iterdir()):
        if not p.is_dir() or not complete(p) or not (p/'edges.csv').exists():continue
        if '_native_cupti_' not in p.name and not p.name.startswith('sg_granite_decode_'):continue
        mapped=p/('clone_map.csv.gz' if (p/'clone_map.csv.gz').is_file() else 'clone_map.csv')
        clones={int(r['node']):int(r['original']) for r in read(mapped)}
        defs=defaultdict(list)
        for r in read(p/'edges.csv'):
            defs[int(r['succ'])].append((int(r['pred']),int(r['dependency_type']),int(r['from_port']),int(r['to_port'])))
        acts=records(p);submits={r['corr']:r for r in acts if r['kind'] in ('runtime','driver') and 'GraphLaunch' in r['name']}
        for (cid,),z in grouped([r for r in acts if r['node'] and r['corr'] in submits],['corr']).items():
            nodes={logical_id(r,clones):r for r in z}
            for n,child in nodes.items():
                for par,typ,src,dst in defs[n]:
                    parent=nodes.get(par)
                    if parent is None:continue
                    delay=child['start']-parent['end']
                    all_edges.append(dict(run=p.name,corr=cid,graph=child['graph'],parent=parent['node'],child=child['node'],type=typ,from_port=src,to_port=dst,parent_start=parent['start'],parent_end=parent['end'],child_start=child['start'],child_end=child['end'],delta_ns=delay,parent_stream=parent['stream'],child_stream=child['stream'],parent_kind=parent['kind'],child_kind=child['kind'],parent_name=parent['name'],child_name=child['name']))
    for (run,typ),rs in grouped(all_edges,['run','type']).items():
        neg=[r for r in rs if r['delta_ns']<0]
        summaries.append(dict(run=run,edge_type=typ,observed_edges=len(rs),successor_started_before_parent_end=len(neg),overlap_over_100ns=sum(r['delta_ns']<-100 for r in rs),largest_overlap_us=-min((r['delta_ns'] for r in neg),default=0)/1000,median_start_minus_end_us=statistics.median(r['delta_ns'] for r in rs)/1000))
    write('actual_edges.csv.gz',all_edges);write('edge_checks.csv',summaries)
if __name__=='__main__':main()
