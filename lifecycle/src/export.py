"""Create a portable publication copy from completed or interrupted attempts; private logs stay on server."""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
import shutil

parser=argparse.ArgumentParser();parser.add_argument("source",type=Path);parser.add_argument("destination",type=Path)
parser.add_argument("--completed",action="store_true")
args=parser.parse_args()
src=args.source.resolve();dst=args.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
allow={"requests.jsonl","controlled.jsonl","exit.json","operators.csv","stdout.csv","release","done.json","queue-exit.json","failures.jsonl",
       "nsys_windows.csv","nsys_activity.csv.gz","nsys_samples.csv.gz","alignment.jsonl"}
span_fields=set("session_id event_id parent_id name kind agent phase task_id request_id branch_id start_ns end_ns thread_cpu_ns first_content_ns turn_id clock success status".split())
manifest=[]
worker_exits={}
for done in src.glob("canonical-*/*/done.json"):
    log=done.parent/"server.log"
    if log.exists():
        end=json.loads(done.read_text())["completed"]
        for pid in re.findall(r"\((?:VllmWorker-[0-9]+|Worker) pid=([0-9]+)\)",log.read_text(errors="replace")):
            worker_exits.setdefault(int(pid),[]).append(end)
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1024*1024),b""):h.update(part)
    return h.hexdigest()
for path in sorted(src.rglob("*")):
    if not path.is_file() or path.is_symlink():continue
    name=path.name;rel=path.relative_to(src);to=dst/rel
    if args.completed and len(rel.parts)>2 and not (src/rel.parts[0]/rel.parts[1]/"done.json").exists():continue
    if "repo" in rel.parts or "history" in rel.parts:continue
    engine=name.startswith("engine-") and name.endswith(".jsonl")
    activity=("activities.csv","anchors.csv","clone_map.csv")
    if name not in allow|{"events.jsonl","config.json","result.json","platform-public.txt","version.txt","gpu_gate.jsonl"} and not engine and name not in activity:continue
    to.parent.mkdir(parents=True,exist_ok=True)
    # Public logs retain run-local IDs and hashes; network, process identity and payload text stay private.
    if name=="events.jsonl":
        with path.open(encoding="utf8") as f,to.open("w",encoding="utf8") as out:
            for line in f:
                r=json.loads(line)
                out.write(json.dumps({k:v for k,v in r.items() if k in span_fields},separators=(",",":"))+"\n")
    elif name=="result.json":
        r=json.loads(path.read_text())
        to.write_text(json.dumps({k:r.get(k) for k in ("success","agent_status","exit_code","model_requests","llm_calls")},separators=(",",":")))
    elif name=="config.json":
        r=json.loads(path.read_text());args_=r.get("args",[])
        for i,key in enumerate(args_):
            if key=="--model":args_[i+1]="${LLAMA}"
            if key=="--chat-template":args_[i+1]="${CHAT_TEMPLATE}"
        if args_:args_[0]="${VLLM_PYTHON}"
        to.write_text(json.dumps(r,indent=2))
    elif name=="gpu_gate.jsonl":
        with path.open() as f,to.open("w") as out:
            for line in f:
                r=json.loads(line)
                own=sum(any(0<=r["unix"]-end<=90 for end in worker_exits.get(pid,[])) for pid in r["other"])
                out.write(json.dumps({"unix":r["unix"],"detected_process_count":len(r["other"]),"verified_exiting_own_workers":own,"foreign_process_count":len(r["other"])-own,"phase":r.get("phase","before_run")})+"\n")
    elif name=="version.txt":
        lines=[line for line in path.read_text().splitlines() if not line.startswith(("-rwx","total "))]
        to.write_text("\n".join(line.replace(line.split()[-1],Path(line.split()[-1]).name) if "/" in line and line.split() else line for line in lines)+"\n")
    elif name=="failures.jsonl":
        with path.open() as f,to.open("w") as out:
            for line in f:
                r=json.loads(line);out.write(json.dumps({"label":r["label"],"t":r["t"],"error":r["error"].replace(str(src.parent),".")})+"\n")
    else:shutil.copyfile(path,to)
    manifest.append(dict(file=rel.as_posix(),source_sha256=digest(path),public_sha256=digest(to),bytes=to.stat().st_size))
(dst/"manifest.json").write_text(json.dumps(manifest,indent=2))
