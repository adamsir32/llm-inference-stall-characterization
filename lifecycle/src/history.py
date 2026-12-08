"""Extract public numeric evidence and retain the provenance of every input."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

parser=argparse.ArgumentParser()
parser.add_argument("--fine",type=Path,required=True)
parser.add_argument("--decode",type=Path,required=True)
parser.add_argument("--traces",type=Path,nargs="*",default=[])
parser.add_argument("--output",type=Path,default=Path("raw/history"))
args=parser.parse_args()
out=args.output;out.mkdir(parents=True,exist_ok=True)
manifest={}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def write(name,rows):
    if not rows:raise ValueError(name)
    with (out/name).open("w",encoding="utf8",newline="") as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
summary=args.fine/"data/RUN_SUMMARY.csv"
manifest["fine/data/RUN_SUMMARY.csv"]=sha(summary)
rows=list(csv.DictReader(summary.open(encoding="utf-8-sig")))
sessions=[];spans=[]
for r in rows:
    if r["formal"]!="True" or r["agent"] not in ("react","lats","local_coding_agent"):continue
    keys="campaign agent session_id task_id phase repeat success tct_session_ms llm_calls tool_calls llm_union_ms tool_union_ms peak_client linked_requests physical_batches input_tokens cached_tokens output_tokens".split()
    sessions.append({k:r[k] for k in keys})
    candidate=next((p for base in [args.fine,*args.traces] if
                    (p:=base/"raw_traces"/r["agent"]/r["session_id"]/"events.jsonl").exists()),None)
    if candidate:
        manifest["trace/"+r["session_id"]]=sha(candidate)
        with candidate.open(encoding="utf8") as f:
            for line in f:
                ev=json.loads(line)
                if ev.get("kind") not in ("llm","tool","session"):continue
                spans.append(dict(session=r["session_id"],agent=r["agent"],kind=ev["kind"],name=ev["name"],
                                  start_ns=ev["start_ns"],end_ns=ev["end_ns"],event=ev["event_id"],parent=ev.get("parent_id")))
write("sessions.csv",sessions)
write("spans.csv",spans)
operator=args.decode/"tables/operator_kick.csv"
manifest["decode/tables/operator_kick.csv"]=sha(operator)
write("operator_kick.csv",list(csv.DictReader(operator.open())))
(out/"sources.json").write_text(json.dumps(manifest,indent=2))
print(len(sessions),"sessions,",len(set(s["session"] for s in spans)),"with spans")
