"""Bundle archive increments plus public run metadata; a completed wave has its own counter snapshots."""
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from relay_failures import confirmed_disconnects
root=Path.cwd();dest=root/"private/public"
subprocess.run([sys.executable,"src/archive.py"],check=True)
catalog=json.loads((dest/"catalog.json").read_text())
previous=set(sys.argv[2:])
for option in sys.argv[2:]:
    if option.startswith("--known="):
        previous.update((root/"private"/Path(option[8:]).name).read_text().splitlines())
def add(t,path,content):
    info=tarfile.TarInfo(path);info.size=len(content);t.addfile(info,io.BytesIO(content))
with tarfile.open(root/"private"/(sys.argv[1]+".tar"),"w") as t:
    from campaign_coverage import coverage
    add(t,"campaign-status.json",json.dumps(coverage(root),indent=2).encode())
    add(t,"catalog.json",(dest/"catalog.json").read_bytes())
    calibrations=[]
    pattern=re.compile(r"autotuned for (\d+)-byte copies in ([\d.]+) ms: (.*?) \(default: (.*?)\); (.*)")
    for log in sorted((root/"raw").glob("v2-pr66511-*/*/server.log")):
        config=log.parent/"config.json"
        if not config.exists() or not (log.parent/"done.json").exists():continue
        case=json.loads(config.read_text())
        for line in log.read_text(errors="replace").splitlines():
            match=pattern.search(line)
            if match:
                calibrations.append(dict(attempt=log.parent.name,mode=case["mode"],rep=case["rep"],
                    observer=case["observe"],entry_bytes=int(match[1]),startup_ms=float(match[2]),
                    selected=match[3],default=match[4],comparison=re.sub(r"\x1b\[[0-9;]*m","",match[5])))
    add(t,"calibrations.json",json.dumps(calibrations,indent=2).encode())
    layouts=[]
    for log in sorted((root/"raw").glob("v2-*/*/server.log")):
        cfg=log.parent/"config.json"
        if not cfg.exists() or not any((log.parent/end).exists() for end in ("done.json","failure.json")):continue
        with log.open(errors="replace") as stream:startup=stream.read(256*1024)
        selected=re.search(r"Using ([A-Z]+) KV cache layout\.",startup)
        backend=re.search(r"Using ([A-Z0-9_]+) attention backend",startup)
        case=json.loads(cfg.read_text());args=case["args"]
        flag="--distributed-executor-backend"
        engine=args[args.index(flag)+1] if flag in args else "automatic"
        layouts.append(dict(attempt=log.parent.name,mode=case["mode"],rep=case["rep"],observer=case["observe"],
                       executor_argument=engine,gpu_layout=selected[1] if selected else None,
                       attention_backend=backend[1] if backend else None))
    add(t,"layout-selection.json",json.dumps(layouts,indent=2).encode())
    for row in catalog:
        if row["sha256"] not in previous:t.add(dest/row["file"],arcname="archives/"+row["file"],recursive=False)
    for package in (root/"private/source-bundles").glob("*.tar.gz"):
        t.add(package,arcname="sources/"+package.name,recursive=False)
    for f in (root/"raw").glob("*"):
        if f.name in ("compatibility.json","merges.json","ports.json","platform.txt","model-hashes.json") or f.name.startswith("runtime-") and f.suffix==".patch":
            add(t,f.name,re.sub(rb"\x1b\[[0-9;]*[A-Za-z]",b"",f.read_bytes()))
    failures=[]
    for line in (root/"raw/failures.jsonl").read_text().splitlines() if (root/"raw/failures.jsonl").exists() else []:
        v=json.loads(line);failures.append(dict(case=str(v["case"]).replace(str(root),"."),error=v["trace"].splitlines()[-1].replace(str(root),".")))
    add(t,"failures.json",json.dumps(failures,indent=2).encode())
    disconnects=[row for f in sorted((root/"raw").glob("v2-*/*/failure.json")) for row in confirmed_disconnects(f.parent)]
    add(t,"relay-failures.json",json.dumps(disconnects,indent=2).encode())
    gates=[]
    for line in (root/"raw/gpu_gate.jsonl").read_text().splitlines():
        v=json.loads(line);gates.append(dict(unix=v["unix"],phase=v.get("phase","before"),foreign_count=len(v["other"])))
    add(t,"gate.jsonl",("\n".join(map(json.dumps,gates))+"\n").encode())
print("complete snapshots",len(catalog))
