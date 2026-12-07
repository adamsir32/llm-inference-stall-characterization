import csv,gzip,io,json,os,statistics
from contextlib import ExitStack
from collections import defaultdict,Counter
from pathlib import Path
P=Path('study');R=Path(os.environ.get('WORK_RAW',P/'raw'));T=P/'tables'
def read(p):
    if not p.exists():return []
    op=gzip.open if p.suffix=='.gz' else open
    with op(p,'rt',newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def data(p):return json.loads(p.read_text(encoding='utf8'))
def write(name,rows):
    T.mkdir(exist_ok=True,parents=True);p=T/name
    with ExitStack() as stack:
        if p.suffix=='.gz':
            raw=stack.enter_context(p.open('wb'))
            compressed=stack.enter_context(gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0))
            f=stack.enter_context(io.TextIOWrapper(compressed,encoding='utf8',newline=''))
        else:
            f=stack.enter_context(p.open('w',encoding='utf8',newline=''))
        if not rows:return
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n');w.writeheader();w.writerows(rows)
def group(rows,keys):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k] for k in keys)].append(r)
    return out
def complete(prefix='*'):
    return sorted(p for p in R.glob(prefix) if (p/'done.json').is_file() and '_partial_' not in p.name)
def med(v):return statistics.median(v) if v else None
def stats(rows,keys,metrics):
    blocks=[]
    for g,items in group(rows,keys+['block']).items():
        r=dict(zip(keys+['block'],g))
        for k in metrics:r[k]=med([float(i[k]) for i in items if i.get(k) not in ('',None)])
        blocks.append(r)
    z=[]
    for g,items in sorted(group(blocks,keys).items()):
        r=dict(zip(keys,g),blocks=len(items))
        for k in metrics:
            vs=[i[k] for i in items if i[k] is not None]
            if vs:r.update({k:med(vs),k+'_min':min(vs),k+'_max':max(vs)})
        z.append(r)
    return z
def where(rows,**criteria):return [r for r in rows if all(str(r[k])==str(v) for k,v in criteria.items())]
def val(x):
    try:return float(str(x).replace(',',''))
    except (ValueError,TypeError):return None
