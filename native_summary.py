"""Match restore trials to their paired resident donor and attribute only observed waits."""
from summarize import T, flat, nr, stats, write
from pathlib import Path
def main():
    rows=[]
    for path in sorted(Path('results').glob('native_ready_*/native.json')):
        if not (path.parent/'done.json').exists():continue
        waves=flat(path)
        base={(w['rep'],w['L']):w for w in waves if w['arm']=='resident'}
        for w in waves:
            g=base[w['rep'],w['L']]
            published=next(t for r,n,t in w['pub'] if r=='donor')
            loads=w['loads']; obs=max([x['observed'] for x in loads],default=None)
            notice=min(w['notices'],default=None)
            admit=min(w['admissions'],default=None)
            assert admit is not None
            rows.append(dict(block=w['block'],rep=w['rep'],L=w['L'],arm=w['arm'],
                copied_MiB=sum(x['size'] for x in loads)/2**20,transfers=len(loads),
                obs_to_notice=nr(notice-obs) if obs is not None and notice is not None else None,
                notice_to_admit=nr(admit-notice) if notice is not None else None,
                ttft=nr(published-w['arrival']),peer_mismatch=sum(w['hashes'][r]!=g['hashes'][r] for r in g['hashes'] if r!='donor'),
                donor_equal=int(w['hashes']['donor']==g['hashes']['donor'])))
    write(T/'native_restore_trials.csv',rows)
    stats('native_restore',rows,['L','arm'],['copied_MiB','transfers','obs_to_notice','notice_to_admit','ttft','peer_mismatch','donor_equal'])
if __name__=='__main__':main()
