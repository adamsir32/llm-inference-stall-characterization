"""Reanalyze independent mature engine traces and counter controls from pinned earlier commits."""
from common import *
from ledger import family
def main():
    base=Path('phase2/raw');rows=[]
    for pattern,engine,model in [('granite_native_cupti_*','vLLM','granite'),('sg_granite_decode_*','SGLang','granite'),('llama_native_cupti_*','vLLM','llama')]:
        for p in sorted(base.glob(pattern)):
            if not (p/'done.json').is_file() or '_partial_' in p.name:continue
            b=int(p.name.split('_')[-1]);acts=read(p/'activities.csv.gz')
            launched={r['corr'] for r in acts if r['kind'] in ('runtime','driver') and 'GraphLaunch' in r['name']}
            for (corr,),batch in group([r for r in acts if r['corr'] in launched and r['kind'] in ('kernel','copy','set') and int(r['node'])],['corr']).items():
                if len(batch)<50:continue
                ends=[];cnt=Counter();tally=Counter()
                for r in batch:
                    lab=family(r['name']) if r['kind']=='kernel' else r['kind']
                    ends.extend([(int(r['start']),1,lab),(int(r['end']),-1,lab)]);cnt[lab]+=1
                t=min(x[0] for x in ends);start=t;alive=Counter()
                for x,d,label in sorted(ends):
                    if x>t:
                        keys=[k for k,v in alive.items() if v>0];phase=keys[0] if len(keys)==1 else ('overlap' if keys else 'unobserved')
                        tally[phase]+=x-t;t=x
                    alive[label]+=d
                assert sum(tally.values())==t-start
                for label,n in tally.items():rows.append(dict(model=model,engine=engine,block=b,corr=corr,family=label,calls=cnt[label],us=n/1e3,share=100*n/(t-start),replay_us=(t-start)/1e3))
    write('prior_replays.csv.gz',rows);write('prior_engines.csv',stats(rows,['model','engine','family'],['calls','us','share','replay_us']))
    auxiliary=[]
    for row in read(Path('phase2/tables/kernel_counters.csv')):
        if row['family'] in ('KV write','norm/elementwise') and row['completed']=='1':
            auxiliary.append(dict(row,block=int(row['run'].split('_')[-1]),model=row['run'].split('_')[2]))
    write('prior_auxiliary_counters.csv',stats(auxiliary,['model','family'],['duration_ns','hbm_read','hbm_write','l2_read_sectors','occupancy_pct','registers','waves','long_scoreboard']))
    hardware=read(P/'reference/dsa/tables/hardware.csv')
    transfer=[]
    for r in hardware:
        if r['source'] not in ('tma','tma_repeat1','tma_repeat2') or r['method'] not in ('B','D'):continue
        transfer.append(dict(r,block={'tma':0,'tma_repeat1':1,'tma_repeat2':2}[r['source']]))
    write('prior_dsa_traffic.csv',stats(transfer,['B','L','pct','G','cache','method'],['duration_ns','dram_B','tma_return_B','l1_return_sec']))
if __name__=='__main__':main()
