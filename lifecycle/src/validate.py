"""Audit deterministic content, joins, transfer accounting and release documents."""
import collections
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote

root=Path(__file__).resolve().parents[1]
def rows(p):
    with (gzip.open if p.suffix==".gz" else open)(p,"rt",encoding="utf8") as f:return list(csv.DictReader(f))
def assert_(ok,details):
    if not ok:raise ValueError(details)
counts=collections.Counter()
for p in (root/"raw").glob("*/*/controlled.jsonl"):
    for r in map(json.loads,p.open(encoding="utf8")):
        counts["controlled_waves"]+=1
        for req in r["donors"]+r["peers"]:
            ids=req["tokens"];ticks=req["pub"]
            assert_(hashlib.sha256(str(ids).encode()).hexdigest()==req["sha"],(p,req["id"]))
            assert_(ticks and ticks[-1][0]==len(ids) and all(a[0]<b[0] and a[1]<=b[1] for a,b in zip(ticks,ticks[1:])),req["id"])
            counts["checked_generated_sequences"]+=1
for p in (root/"raw").glob("*/*/engine-*.jsonl"):
    with p.open(encoding="utf8") as f:
        for r in map(json.loads,f):
            if r["kind"]=="verify":
                assert_(r["bytes"]>0 and r["host"]==r["device"],(p,r["job"]))
                counts["native_KV_sampled_jobs"]+=1;counts["native_KV_sampled_bytes"]+=r["bytes"]
for p in (root/"raw").glob("alignment-*/*/alignment.jsonl"):
    for r in map(json.loads,p.open(encoding="utf8")):
        req=r["request"]
        digest=hashlib.sha256(str(req["tokens"]).encode()).hexdigest()
        assert_(len(req["tokens"])==8 and digest==req["sha"]==r["prime_hash"],(p,r["length"],r["trial"]))
        counts["verified_warm_boundary_requests"]+=1
for pattern in ("dma-r*","prequeue-r*","layout-r*"):
    for p in (root/"raw").glob(pattern+"/*/stdout.csv"):
        if not (p.parent/"done.json").exists():continue
        for r in rows(p):
            assert_(r["verified"]=="1",p)
            counts[pattern.split("-")[0]+"_verified_trials"]+=1
for p in (root/"raw").glob("operators-*/*/operators.csv"):
    for r in rows(p):
        assert_(int(r["correct"])==1,p);counts["operator_verified_trials"]+=1
jfile=root/"tables"/"agent_restore_jobs.csv"
if jfile.exists():
    existing=set()
    for r in rows(jfile):
        key=r["run"],r["job"]
        assert_(key not in existing and int(r["entries"])>0 and int(r["bytes"])>0 and r["worker_ok"]=="True",key)
        existing.add(key)
    counts["uniquely_joined_real_agent_H2D_jobs"]=len(existing)
farm=root/"tables"/"agent_fragment_sizes.csv"
if farm.exists() and jfile.exists():
    assert_(sum(int(r["bytes"]) for r in rows(farm))==sum(int(r["bytes"]) for r in rows(jfile)),"real-agent fragment-byte mismatch")
cu=root/"tables/live_cupti.csv"
if cu.exists():
    for r in rows(cu):
        if r["attention_ns"]:assert_(int(r["attention_ns"])>=int(r["last_h2d"]),r["rid"])
        assert_(int(r["compute_overlap_ns"])<=int(r["copy_intervals_ns"]),r["rid"])
        counts["byte_matched_CUPTI_H2D_jobs"]+=r["byte_match"]=="True"
md=(root/"REPORT.md").read_text(encoding="utf8")
for link in re.findall(r"\]\(([^)]+)\)",md):
    if link.startswith(("https://","http://","#")):continue
    assert_((root/unquote(link)).exists(),link)
html=(root/"index.html").read_text(encoding="utf8")
assert_(html.count('src="data:image/')==md.count("!["),"HTML figure mismatch")
counts["embedded_figures"]=html.count('src="data:image/')
(root/"tables/audit.json").write_text(json.dumps(counts,indent=2)+"\n",encoding="utf8")
print(dict(counts))
