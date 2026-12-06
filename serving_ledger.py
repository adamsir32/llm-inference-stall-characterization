"""Partition profiled HTTP demand windows, clipping CUPTI device intervals across worker processes."""
from summarize import *
from ledger import intervals
def main():
    totals=[];blocks=[]
    for path in sorted(Path('results').glob('*profile*/kineto.csv.gz')):
        cfg=flat(path.parent/'done.json');wave=flat(path.parent/'http.json')[0]
        wstart=wave['start'];wend=wave['text_end'];records=read(path)
        acts=[r for r in records if r['category'] in ('kernel','gpu_memcpy','gpu_memset') and int(r['mono_end_ns'])>wstart and int(r['mono_start_ns'])<wend]
        if not acts:continue
        ev=defaultdict(Counter);ev[wstart];ev[wend];cat=Counter();dev_count=Counter()
        for r in acts:
            k='compute' if r['category']=='kernel' else 'transfer'
            l=max(wstart,int(r['mono_start_ns']));e=min(wend,int(r['mono_end_ns']))
            if e<=l:continue
            ev[l][k]+=1;ev[e][k]-=1;dev_count[k]+=1
        spans=[]
        for l,e,state in intervals(ev):
            typ='+'.join(state) if state else 'no_observed_activity';cat[typ]+=e-l
            if spans and spans[-1]['kind']==typ:spans[-1]['end_ns']=e
            else:spans.append(dict(framework=cfg['framework'],model=cfg['family'],kind=typ,start_ns=l,end_ns=e))
        blocks+=spans
        assert sum(cat.values())==wend-wstart
        totals.append(dict(framework=cfg['framework'],model=cfg['family'],window_ms=nr(wend-wstart),kernels=dev_count['compute'],transfers=dev_count['transfer'],**{k:nr(cat[k]) for k in ['compute','transfer','compute+transfer','no_observed_activity']},max_no_activity_ms=max([nr(x['end_ns']-x['start_ns']) for x in spans if x['kind']=='no_observed_activity'] or [0])))
    write(T/'serving_device.csv',totals);write(T/'serving_intervals.csv.gz',blocks)
if __name__=='__main__':main()
