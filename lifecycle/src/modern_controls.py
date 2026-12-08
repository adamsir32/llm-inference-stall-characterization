"""Matched copy-only vs decode-only waves from the existing vLLM 0.34 baseline."""
import csv
from pathlib import Path
from collections import defaultdict
from statistics import median

root=Path(__file__).resolve().parents[1]
rows=[]
for name in ("modern_dma_trials","dma4_trials"):
    with (root.parent/"tables"/(name+".csv")).open() as f:data=list(csv.DictReader(f))
    by={(r["block"],r["rep"]):r for r in data if r["arm"]=="none"}
    for r in data:
        if r["arm"]=="none":continue
        b=by[r["block"],r["rep"]]
        correct=r.get("matching",r.get("same"))=="True" and b.get("matching",b.get("same"))=="True"
        rows.append(dict(source=name,MiB=int(r["mib"]),arm=r["arm"],block=int(r["block"]),rep=int(r["rep"]),correct=correct,
                         wave_delta_ms=float(r["wave_ms"])-float(b["wave_ms"]),max_itl_delta_ms=float(r["max_itl"])-float(b["max_itl"]),
                         copy_ms=float(r["copy_ms"])))
with (root/"tables/historical_copy_only.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
groups=defaultdict(lambda:defaultdict(list))
for r in rows:
    if r["correct"]:groups[r["MiB"],r["arm"]][r["block"]].append(r)
for k,b in sorted(groups.items()):
    print(k,len(b),*(round(median(median(x[m] for x in v) for v in b.values()),3) for m in ("copy_ms","wave_delta_ms","max_itl_delta_ms")))
