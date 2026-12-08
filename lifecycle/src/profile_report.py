"""Compare normal timings with Nsight traces and expose counter sampling coverage."""
from collections import defaultdict
import csv,gzip
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parents[1];raw=root/"raw";tables=root/"tables"
def read(p):
    with (gzip.open if p.suffix==".gz" else open)(p,"rt",encoding="utf8") as f:return list(csv.DictReader(f))
def save(name,rows):
    if rows:
        with (tables/name).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
counts=[];dist=[];perf=[]
for fam in ("dma","operators"):
    for p in raw.glob(fam+"-nsys/*/nsys_windows.csv"):
        windows=read(p);per=defaultdict(list)
        sf=p.parent/"nsys_samples.csv.gz"
        if sf.exists():
            for s in read(sf):per[s["range"],s["metric"]].append(float(s["value"]))
        for (key,metric),vs in sorted(per.items()):
            counts.append(dict(family=fam,range=key,metric=metric,samples=len(vs),median=median(vs),minimum=min(vs),maximum=max(vs)))
        for w in windows:dist.append(dict(family=fam,**w))
    files=list(raw.glob(fam+"-focus/*/"+("operators.csv" if fam=="operators" else "stdout.csv")))
    profs=list(raw.glob(fam+"-nsys/*/"+("operators.csv" if fam=="operators" else "stdout.csv")))
    if files and profs:
        def parsed(path):
            if fam=="operators":return read(path)
            with path.open() as f:clean=[l for l in f if l.startswith("rep,") or (l[:1].isdigit() and len(l.split(","))==18)]
            return list(csv.DictReader(clean))
        fields=("op","mode","trial") if fam=="operators" else ("kib","mode","trial")
        left={tuple(r[k] for k in fields):r for r in parsed(files[-1])}
        for b in parsed(profs[-1]):
            key=tuple(b[k] for k in fields)
            if key not in left:continue
            for metric in (("op_ms","copy_ms") if fam=="operators" else ("wall_us",)):
                try:u,v=float(left[key][metric]),float(b[metric])
                except (KeyError,TypeError,ValueError):continue
                if u>0:perf.append(dict(family=fam,case="/".join(key),metric=metric,plain=u,profiled=v,change_pct=100*(v/u-1)))
save("sampled_gpu_metrics.csv",counts);save("nsys_windows.csv",dist);save("profiler_perturbation.csv",perf)
print(len(counts),"device-wide sample windows",len(dist),"range summaries",len(perf),"paired profile costs")
