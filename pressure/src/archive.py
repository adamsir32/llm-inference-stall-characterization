"""Create one immutable compressed archive per attempted condition, preserving hashes for originals."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile
import time
import sys

root=Path.cwd();raw=root/"raw";dest=root/"private"/"public";dest.mkdir(parents=True,exist_ok=True)
spans=set("session_id event_id parent_id name kind agent phase task_id request_id branch_id start_ns end_ns thread_cpu_ns first_content_ns turn_id clock success status".split())
def sha(data):return hashlib.sha256(data).hexdigest()
def clean_text(s):
    return re.sub(r"/home/[^ /,\\\"']+","$HOME",s.replace(str(root),"."))
def take(path):
    name=path.name
    direct={"before.json","after.json","data.csv","layers.jsonl","foreground.jsonl","joins.jsonl","fixed-batches.jsonl","done.json","failure.json","command.json","requests.jsonl","exit.json","config.json","events.jsonl","result.json","activities.csv","anchors.csv","tools.json","timeline.csv.gz","calibration-source.py"}
    return name in direct or name in ("runtime.json","build.json","profile-build.json","backend.jsonl","recompute.jsonl","counterfact.jsonl","counter-prime.json","readiness.jsonl","split-ready.jsonl") or (name.startswith(("engine-","io-","source-","tools-","imports-","layout-")) and name.endswith((".jsonl",".json")))
def encode(path,data):
    name=path.name
    if name=="events.jsonl":
        return b"".join((json.dumps({k:v for k,v in r.items() if k in spans},separators=(",",":"))+"\n").encode() for r in map(json.loads,data.splitlines()) )
    if name in ("config.json","command.json","failure.json"):
        s=data.decode()
        s=clean_text(s)
        if name=="config.json":
            r=json.loads(s)
            if r.get("args"):
                a=r["args"];a[0]="$VLLM_PYTHON"
                for flag,sub in (("--model","$LLAMA"),("--chat-template","$CHAT_TEMPLATE")):
                    if flag in a:a[a.index(flag)+1]=sub
            s=json.dumps(r,indent=2)
        return s.encode()
    if name=="result.json":
        r=json.loads(data)
        result={k:r[k] for k in ("success","agent_status","exit_code","model_requests","llm_calls","success_predeclared","status") if k in r}
        if r.get("error"):result["error_type"]=re.split(r"[( :]",str(r["error"]),maxsplit=1)[0]
        return json.dumps(result,separators=(",",":")).encode()
    if name.startswith("source-") and name.endswith(".json"):
        r=json.loads(data)
        from source_eval import score
        r.update(score(r))
        for q in r["requests"]:q.pop("output",None)
        return json.dumps(r,separators=(",",":")).encode()
    return data
def member(tar,name,data):
    info=tarfile.TarInfo(name);info.size=len(data);info.mtime=0
    tar.addfile(info,io.BytesIO(data))
for series in sorted(raw.iterdir()):
    if not series.is_dir():continue
    for run in sorted(series.iterdir()):
        if not run.is_dir() or not ((run/"done.json").exists() or (run/"failure.json").exists()):continue
        tag=series.name+"_"+run.name
        archive=dest/(tag+".tar.gz")
        if archive.exists():continue
        tmp=archive.with_suffix(".tmp")
        hashes=[]
        with tmp.open("wb") as fp,gzip.GzipFile(filename="",mode="wb",compresslevel=5,fileobj=fp,mtime=0) as gz,tarfile.open(fileobj=gz,mode="w|") as pack:
            for folder,dirs,files in os.walk(run):
                dirs[:]=[d for d in dirs if d!="repo"]
                for name in sorted(files):
                    path=Path(folder)/name
                    if path.is_symlink() or not take(path):continue
                    data=path.read_bytes();pub=encode(path,data);rel=path.relative_to(run).as_posix()
                    member(pack,rel,pub)
                    hashes.append((rel,len(data),sha(data),len(pub),sha(pub)))
            member(pack,"manifest.json",json.dumps(hashes,separators=(",",":")).encode())
        tmp.replace(archive)
catalog=[]
for a in sorted(dest.glob("*.tar.gz")):
    h=hashlib.file_digest(a.open("rb"),"sha256").hexdigest()
    catalog.append(dict(file=a.name,bytes=a.stat().st_size,sha256=h))
(dest/"catalog.json").write_text(json.dumps(catalog,indent=2)+"\n")
print("archives",len(catalog),"MiB",round(sum(r["bytes"] for r in catalog)/2**20,2))
