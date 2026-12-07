import csv,gzip,json,math,statistics
from pathlib import Path
from collections import defaultdict,Counter
R=Path('phase2/raw');T=Path('phase2/tables')
def read(p):
    op=gzip.open if p.suffix=='.gz' else open
    with op(p,'rt',newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,rows):
    if not rows:return
    T.mkdir(exist_ok=True,parents=True);p=T/name;op=gzip.open if p.suffix=='.gz' else open
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with op(p,'wt',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def grouped(rs,keys):
    out=defaultdict(list)
    for row in rs:out[tuple(row[k] for k in keys)].append(row)
    return out
def aggregate(name,rows,keys,metrics):
    blocks=[]
    for tup,rs in sorted(grouped(rows,keys+['block']).items()):
        x=dict(zip(keys+['block'],tup),observations=len(rs))
        for k in metrics:
            vals=[float(r[k]) for r in rs if r.get(k) not in (None,'') and math.isfinite(float(r[k]))]
            if vals:x[k]=statistics.median(vals)
        blocks.append(x)
    write(name+'_blocks.csv',blocks);summary=[]
    for tup,rs in sorted(grouped(blocks,keys).items()):
        x=dict(zip(keys,tup),blocks=len(rs))
        for k in metrics:
            vals=[r[k] for r in rs if k in r]
            if vals:x[k]=statistics.median(vals);x[k+'_lo']=min(vals);x[k+'_hi']=max(vals)
        summary.append(x)
    write(name+'.csv',summary);return summary
def merge(spans):
    out=[]
    for a,b in sorted(spans):
        if b<=a:continue
        if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:out.append((a,b))
    return out
def gaps(lo,hi,spans):
    cur=lo;res=[]
    for a,b in merge(spans):
        if b<=lo or a>=hi:continue
        if a>cur:res.append((cur,a))
        cur=max(cur,min(hi,b))
    if cur<hi:res.append((cur,hi))
    return res
def overlap(spans,a,b):
    return sum(max(0,min(y,b)-max(x,a)) for x,y in spans if x<b and y>a)
def content(p):return json.loads(p.read_text(encoding='utf8'))
def complete(p):return (p/'done.json').exists() and '_partial_' not in p.name and not p.name.endswith('_initial')
