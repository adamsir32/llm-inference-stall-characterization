"""Export overlapped copies and NVTX ranges; the database and .nsys-rep remain in the H100 run directory."""
import csv
import gzip
import sqlite3
import subprocess as sp
import sys
from pathlib import Path

folder=Path(sys.argv[1]);db=folder/"arb.sqlite"
if not db.exists():sp.run(["/usr/local/cuda/bin/nsys","export","--type","sqlite","--output",str(db),str(folder/"arb.nsys-rep")],check=True)
conn=sqlite3.connect(db)
names={r[0] for r in conn.execute("select name from sqlite_master where type='table'")}
strings=dict(conn.execute("select id,value from StringIds"))
ranges=[]
for a,b,text,key in conn.execute("select start,end,text,textId from NVTX_EVENTS where end is not null"):
    label=text or strings.get(key,"")
    if label.startswith("arb/"):ranges.append((a,b,label))
with gzip.open(folder/"timeline.csv.gz","wt",newline="") as out:
    w=csv.writer(out);w.writerow(["range","kind","start","end","direction","bytes","stream","corr","name"])
    for a,b,label in sorted(ranges):
        w.writerow([label,"range",a,b,"",0,"","",""])
        for s,e,d,n,stream,corr in conn.execute("select start,end,copyKind,bytes,streamId,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY where start >= ? and end <= ? order by start",(a,b)):
            w.writerow([label,"copy",s,e,d,n,stream,corr,""])
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME","CUPTI_ACTIVITY_KIND_DRIVER"):
            if table not in names:continue
            for s,e,name,corr in conn.execute("select start,end,nameId,correlationId from "+table+" where start>=? and end<=?",(a,b)):
                w.writerow([label,"api",s,e,"",0,"",corr,strings.get(name,"")])
if not ranges:raise RuntimeError("no completed arbitration NVTX ranges")
print("exported ranges",len(ranges))
