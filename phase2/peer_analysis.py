"""Paired negative controls and online-peer ITL for the native KV experiments."""
from common import *

def main():
    trials=[];phases=[]
    for p in R.glob('restore_*_timing_*'):
        if not complete(p):continue
        _,policy,_,block=p.name.split('_')
        for w in content(p/'waves.json'):
            pubs=defaultdict(list)
            for req,n,t in w['pub']:pubs[req].append((n,t))
            peers=[v for req,v in pubs.items() if req.startswith('peer')]
            itls=[(end-start)/1e6/(n2-n1) for v in peers for (n1,start),(n2,end) in zip(v,v[1:]) if n2>n1]
            donor_complete=max(v[-1][1] for req,v in pubs.items() if req.startswith('p2donor'))
            s=pubs['summary']
            tx=w['agent']
            phases.append(dict(policy=policy,block=int(block),**{k:w[k] for k in ['B','L','D','phase','arm','rep']},agent_ms=(s[-1][1]-w['arrival'])/1e6,donors_ms=(donor_complete-w['arrival'])/1e6,donor_to_tool_ms=(tx['tool_start']-donor_complete)/1e6,tool_ms=(tx['tool_end']-tx['tool_start'])/1e6,tool_to_summary_first_ms=(s[0][1]-tx['tool_end'])/1e6,summary_decode_ms=(s[-1][1]-s[0][1])/1e6,wave_ms=(w['end']-w['start'])/1e6,median_peer_itl_ms=statistics.median(itls),max_peer_itl_ms=max(itls),last_peer_ms=(max(v[-1][1] for v in peers)-w['start'])/1e6))
    write('peer_and_agent_phases.csv',phases)
    keys=['B','L','D','phase','rep','block']
    for key,z in grouped(phases,keys).items():
        arms={(r['policy'],r['arm']):r for r in z}
        for p in ['early','sync','budget']:
            if not all((pol,a) in arms for pol in [p,'native'] for a in ['restore','resident']):continue
            def gain(arm,k):return arms['native',arm][k]-arms[p,arm][k]
            r=dict(zip(keys,key),policy=p)
            for k in ['agent_ms','donors_ms','tool_to_summary_first_ms','last_peer_ms','median_peer_itl_ms','max_peer_itl_ms','wave_ms']:
                a,b=gain('restore',k),gain('resident',k)
                r['restore_'+k]=a;r['resident_'+k]=b;r['net_'+k]=a-b
            trials.append(r)
    measures=[k for k in trials[0] if k.startswith(('net_','restore_','resident_'))] if trials else []
    aggregate('restore_net',trials,['policy','B','L','D','phase'],measures)
if __name__=='__main__':main()
