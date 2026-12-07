"""Compare one live graph with itself before, during and after CUPTI activity tracing."""
from common import *
from graph_analysis import records

def main():
    trials=[];paired=[]
    for p in R.glob('*_native_probe_*'):
        if not complete(p):continue
        cfg=content(p/'config.json')
        z=read(p/'crossover.csv')
        for r in z:trials.append(dict(model=cfg['family'],block=cfg['block'],**r))
        lookup={mode:[float(x['device_us']) for x in z if x['mode']==mode] for mode in ['before','on','after']}
        before,on,after=(statistics.median(lookup[k]) for k in ('before','on','after'))
        events=records(p/'traced')
        launches={r['corr']:r for r in events if r['kind'] in ('driver','runtime') and 'GraphLaunch' in r['name']}
        by=grouped([r for r in events if r['corr'] in launches and r['kind'] in ('kernel','set','copy')],['corr'])
        inside=[]
        for group in by.values():
            spans=merge([(r['start'],r['end']) for r in group])
            inside.append(sum(b-a for a,b in gaps(spans[0][0],spans[-1][1],spans))/1e3)
        paired.append(dict(model=cfg['family'],block=cfg['block'],before_us=before,on_us=on,after_us=after,delta_us=on-(before+after)/2,delta_pct=100*(on/((before+after)/2)-1),post_minus_pre_us=after-before,captured_replays=len(inside),trace_inner_blank_us=statistics.median(inside) if inside else None))
    aggregate('crossover',trials,['model','mode'],['device_us','host_submit_us','sm_MHz','power_mW'])
    aggregate('crossover_paired',paired,['model'],['before_us','on_us','after_us','delta_us','delta_pct','post_minus_pre_us','captured_replays','trace_inner_blank_us'])
if __name__=='__main__':main()
