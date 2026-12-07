"""Count executed auxiliary operators and bound the time exposed in a measured window."""
from common import *


def main():
    rows=read(T/'exposure_blocks.csv')
    jobs=read(T/'kernel_inventory.csv.gz')
    raw=[]
    families={'route/align','router/combine','KV write','quantize/scale','norm/fused norm','activation',
              'attention reduction','embedding/rope/index','sample/select','other elementwise','copy/fill kernel'}
    calls=Counter()
    for k in jobs:
        if k['kind']=='kernel':
            calls[k['model'],k['block'],k['work'],k['family']]+=int(k['count'])
    for r in rows:
        if r['family'] not in families:continue
        key=tuple(r[k] for k in ['model','block','work','family'])
        f=float(r['pct_window'])/100
        raw.append(dict(r,kernel_invocations=calls[key],ideal_speed=1/(1-f) if f<1 else None,
                        fraction_to_remove_for_1p05=(1-1/1.05)/f if f else None))
    write('auxiliary_trials.csv',raw)
    write('auxiliary.csv',stats(raw,['model','work','family'],['kernel_invocations','ms','pct_window','ideal_speed','fraction_to_remove_for_1p05']))


if __name__=='__main__':
    main()
