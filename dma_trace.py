"""Interval intersection of an injected H2D and actual kernels in modern vLLM CUPTI traces."""
import csv,gzip,hashlib,json,sys
from pathlib import Path
dst=Path('results/dma4_profile_0');rows=[]
if not dst.exists():sys.exit(0)
with gzip.open(dst/'activities.csv.gz','wt',newline='') as fo:
    w=csv.writer(fo);w.writerow(['arm','kind','start_us','end_us','bytes','stream','name'])
    for p in sorted(Path('local').glob('dma4_*.json.gz')):
        d=json.load(gzip.open(p,'rt'));kerns=[];big=[];first=min(x['ts'] for x in d['traceEvents'] if x.get('cat')=='kernel');arm=p.name.split('_')[1].split('.')[0]
        for x in d['traceEvents']:
            cat=x.get('cat')
            if cat not in ('kernel','gpu_memcpy','gpu_memset') or x.get('ph')!='X':continue
            l=x['ts']-first;r=l+x['dur'];args=x.get('args',{});size=int(args.get('bytes',0) or 0)
            w.writerow([arm,cat,l,r,size,args.get('stream'),x.get('name','')])
            if cat=='kernel':kerns.append((l,r))
            if cat=='gpu_memcpy' and size>=4*1024**3:big.append((l,r))
        for l,r in big:
            prev=l;actual=0
            for x,y in sorted(kerns):
                s=max(l,x,prev);e=min(r,y)
                if e>s:actual+=e-s;prev=e
            rows.append(dict(arm=arm,copy_ms=(r-l)/1000,intersection_ms=actual/1000,nonkernel_ms=(r-l-actual)/1000))
if rows:
    with (dst/'overlap.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
