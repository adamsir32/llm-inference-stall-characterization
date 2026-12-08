"""Independent-process summary for the source-identical CPU-only layout probe."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median,mean,stdev
from math import sqrt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
groups=defaultdict(lambda:defaultdict(list))
for path in (root/"raw").glob("cpu-lists-v2-*/lists.csv"):
    with path.open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==420 and all(r["correct"]=="1" for r in rows)
    manifest=json.loads((path.parent/"source.json").read_text())
    assert manifest["worker_sha256"]=="4791ba53822fa9640a1ff3e2c7abf4e840b6a77c2461b6c76141596c368cad94"
    for r in rows:
        key=tuple(int(r[k]) for k in ("MiB","canonical","tensor_refs","fragments_per_ref","entry_bytes","entries"))
        groups[key][manifest["block"]].append(r)
stats=[]
for key,blocks in sorted(groups.items()):
    assert len(blocks)==5
    r=dict(zip(("MiB","canonical","tensor_refs","fragments_per_ref","entry_bytes","entries"),key))
    for metric in ("thread_us","wall_us"):
        units=[median(float(x[metric]) for x in b) for b in blocks.values()]
        half=2.776445*stdev(units)/sqrt(len(units))
        r.update({metric:median(units),metric+"_mean":mean(units),metric+"_lo":mean(units)-half,metric+"_hi":mean(units)+half})
    stats.append(r)
with (root/"tables/host_lists.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
fig,ax=plt.subplots(figsize=(8,4.3))
for c,refs,frags in [(0,1,1),(0,32,1),(0,64,1),(1,1,32),(1,32,1)]:
    rs=[r for r in stats if (r["canonical"],r["tensor_refs"],r["fragments_per_ref"])==(c,refs,frags)]
    ax.plot([r["MiB"] for r in rs],[r["thread_us"] for r in rs],marker=".",label=f"{'canonical' if c else 'direct'}: {refs} refs × {frags} fragments")
ax.set_xscale("log",base=2);ax.set_yscale("log");ax.set(xlabel="Logical KV transfer (MiB)",ylabel="Thread time (µs)",title="Installed vLLM descriptor fill | CPU only")
ax.legend(fontsize=8);ax.grid(alpha=.18);fig.tight_layout();fig.savefig(root/"figures/host_lists.png",dpi=170)
for r in stats:
    if r["MiB"]==1024:print(r["canonical"],r["tensor_refs"],r["fragments_per_ref"],r["entries"],round(r["thread_us"],2),round(r["wall_us"],2),round(r["thread_us_lo"],2),round(r["thread_us_hi"],2))
