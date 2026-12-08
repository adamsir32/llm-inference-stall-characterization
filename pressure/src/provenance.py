"""Freeze the executed sources and binary fingerprints without copying model weights to publication."""
import hashlib
import json
from pathlib import Path
import tarfile

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def record(out,command=None):
    root=Path.cwd();src=Path(__file__).resolve().parent
    code={p.name:digest(p) for p in sorted(src.iterdir()) if p.suffix in (".cu",".py")}
    fingerprint=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()
    dest=root/"private/source-bundles";dest.mkdir(exist_ok=True)
    target=dest/(fingerprint+".tar.gz")
    if not target.exists():
        tmp=target.with_suffix(".tmp")
        with tarfile.open(tmp,"w:gz") as tar:
            for name in code:tar.add(src/name,arcname="src/"+name)
        tmp.replace(target)
    binary=None
    if command and Path(command[0]).is_file():binary=digest(Path(command[0]))
    (out/"build.json").write_text(json.dumps(dict(source_id=fingerprint,source_files=code,executable_sha256=binary),indent=2))
