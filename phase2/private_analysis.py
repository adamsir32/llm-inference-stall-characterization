"""Isolate the donor's KV recovery from incidental prefix reuse by the follow-up summary."""
from common import *

def main():
    matched=[];pairs=defaultdict(dict)
    for d in R.glob('summaryprivate_*'):
        if not complete(d):continue
        _,p,b=d.name.split('_')
        for v in content(d/'waves.json'):
            key=(int(b),v['B'],v['L'],v['D'],v['phase'],v['arm'],v['rep'])
            pairs[key][p]=v
    for (block,B,L,D,phase,arm,rep),p in pairs.items():
        if not all(k in p for k in ('native','budget')):continue
        def times(w):
            donor=min(t for r,n,t in w['pub'] if r=='p2donor0')
            end=max(t for r,n,t in w['pub'] if r=='summary')
            return [(end-w['arrival'])/1e6,(w['end']-w['start'])/1e6,(donor-w['arrival'])/1e6]
        a,b=times(p['native']),times(p['budget'])
        matched.append(dict(block=block,B=B,L=L,D=D,phase=phase,arm=arm,rep=rep,agent_speedup=a[0]/b[0],wave_speedup=a[1]/b[1],agent_gain_ms=a[0]-b[0],donor_gain_ms=a[2]-b[2],native_summary_cached=p['native'].get('summary_cached_tokens'),budget_summary_cached=p['budget'].get('summary_cached_tokens'),same_hashes=int(p['native']['hashes']==p['budget']['hashes'])))
    write('private_summary_pairs.csv',matched)
    aggregate('private_summary',matched,['B','L','D','phase','arm'],['agent_speedup','wave_speedup','agent_gain_ms','donor_gain_ms','native_summary_cached','budget_summary_cached','same_hashes'])
if __name__=='__main__':main()
