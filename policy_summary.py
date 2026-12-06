"""Recovered-state and live-request outcomes under the two native scheduling modes."""
from pathlib import Path
from summarize import flat,nr,write,stats,T
import statistics as st
def main():
    rows=[];http=[]
    for p in sorted(Path('results').glob('native_*_*/native.json')):
        if not (p.parent/'done.json').exists():continue
        if p.parent.name.split('_')[1] not in ['sync','check']:continue
        s=flat(p.parent/'done.json');waves=flat(p);resident={(w['rep'],w['L']):w for w in waves if w['arm']=='resident'}
        for w in waves:
            g=resident[w['rep'],w['L']];n=min(w['notices'],default=None);a=w['admissions'][0]
            p0=lambda x:min(t for r,k,t in w['pub'] if r==x)
            ob=max((z['observed'] for z in w['loads']),default=None)
            rows.append(dict(block=w['block'],rep=w['rep'],L=w['L'],arm=w['arm'],async_on=int(s['async_scheduling']),bytes=sum(z['size'] for z in w['loads']),obs_notice=nr(n-ob) if ob and n else None,notice_admit=nr(a-n) if n else None,steps_fully_between=sum(n<=l and e<=a for l,e in w['step_bounds']) if n else None,donor_ttft=nr(p0('donor')-w['arrival']),join=nr(max(t for _,_,t in w['pub'])-w['step_bounds'][0][0]),all_sha_match=int(g['hashes']==w['hashes']),signature='|'.join(w['hashes'][k] for k in sorted(w['hashes']))))
    sig={(w['block'],w['rep'],w['L'],w['arm']):w['signature'] for w in rows if w['async_on']}
    for x in rows:x['matches_default']=int(x['signature']==sig[x['block'],x['rep'],x['L'],x['arm']])
    write(T/'restore_policy_trials.csv',rows);stats('restore_policy',rows,['async_on','L','arm'],['obs_notice','notice_admit','steps_fully_between','donor_ttft','join','all_sha_match','matches_default'])
    for p in Path('results').glob('*http_restore_*/http_restore.json'):
        if not (p.parent/'done.json').exists():continue
        ws=flat(p);base={(x['rep'],x['L']):x for x in ws if x['arm']=='resident'}
        for w in ws:
            v=w['donor'];g=base[w['rep'],w['L']];dt={k:t-w['before'].get(k,0) for k,t in w['after'].items()}
            metric=lambda word:next((r for k,r in dt.items() if word in k),None)
            bs=metric('load_bytes');allr=[v]+w['peers']
            http.append(dict(async_on=int(not p.parent.name.startswith('sync_')),block=w['block'],rep=w['rep'],L=w['L'],arm=w['arm'],ttft=nr(v['pub'][0][1]-v['arrival']),join=nr(max(z['pub'][-1][1] for z in allr)-min(z['arrival'] for z in allr)),load_MiB=bs/2**20 if bs is not None else None,external_hits=metric('external_prefix_cache_hits'),donor_equal=int(v['sha']==g['donor']['sha']),peer_mismatch=sum(a['sha']!=b['sha'] for a,b in zip(w['peers'],g['peers'])),trigger_skew_ms=nr(v['arrival']-next(t for n,t in w['peers'][0]['pub'] if n>=4))))
    write(T/'http_restore_trials.csv',http);stats('http_restore',http,['async_on','L','arm'],['ttft','join','load_MiB','external_hits','donor_equal','peer_mismatch','trigger_skew_ms'])
    base={(r['block'],r['rep'],r['async_on'],r['L']):r for r in http if r['arm']=='resident'}
    pairs=[]
    for r in http:
        if r['arm']!='restore':continue
        g=base[r['block'],r['rep'],r['async_on'],r['L']]
        pairs.append(dict(block=r['block'],rep=r['rep'],async_on=r['async_on'],L=r['L'],added_ttft=r['ttft']-g['ttft'],added_join=r['join']-g['join'],added_MiB=r['load_MiB']-g['load_MiB']))
    write(T/'http_restore_pairs.csv',pairs);stats('http_restore_paired',pairs,['async_on','L'],['added_ttft','added_join','added_MiB'])
if __name__=='__main__': main()
