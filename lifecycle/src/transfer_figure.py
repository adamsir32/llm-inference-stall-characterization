"""Show one byte-matched serving trace on a common clock, preserving simultaneous work."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1];p=root/"tables/live_cupti.csv"
if not p.exists():raise SystemExit()
with p.open() as f:rows=[r for r in csv.DictReader(f) if r["byte_match"]=="True" and r["attention_ns"] and r["request_arrival_ns"] and r["first_token_ns"]]
if not rows:raise SystemExit()
r=next((r for r in rows if r["run"].startswith("cupti-repeat/")),rows[0])
job=int(r["job"]);origin=int(r["request_arrival_ns"])
def t(x):return (int(x)-origin)/1e6
events=[]
for path in (root/"raw"/r["run"]).glob("engine-*.jsonl"):
    for e in map(json.loads,path.open(encoding="utf8")):
        if e.get("job")==job:events.append(e)
fig,ax=plt.subplots(figsize=(10,4.3))
for kind,y,color in [("list",4,"#8f6039"),("submit",3,"#9b6230")]:
    for e in events:
        if e["kind"]==kind:
            l,h=t(e["start"]),t(e["end"]);ax.barh(y,h-l,left=l,height=.23,color=color)
a,b=t(r["first_h2d"]),t(r["last_h2d"])
ax.barh(2,b-a,left=a,height=.3,color="#28738c")
for k,y,color,marker,lab in [("poll_ns",1,"#404b5a","o","Worker poll"),("scheduler_notice_ns",1,"#b24743","v","Scheduler receipt"),
        ("batch_ns",.72,"#444677","^","Admission"),("attention_ns",0,"#343e40","D","First attention"),
        ("first_token_ns",0,"#008275","o","First output token")]:
    if r.get(k):ax.scatter(t(r[k]),y,s=42,color=color,marker=marker,label=lab)
ax.axvline(0,color="#888",ls=":",lw=.8)
ax.set(yticks=[0,1,2,3,4],yticklabels=["Consumer / output","Completion / admission","H2D activity","Worker submission","Copy list"],
       xlabel="Milliseconds since HTTP arrival",title=f"Shared vLLM service | {int(r['matched_bytes'])//2**20} MiB byte-matched restore")
ax.grid(axis="x",alpha=.2);ax.legend(loc="upper right",fontsize=8)
fig.tight_layout();fig.savefig(root/"figures/live_restore_stages.png",dpi=175);plt.close(fig)
