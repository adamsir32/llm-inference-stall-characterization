"""Freeze the executed sources and binary fingerprints without copying model weights to publication."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
controller_source_id=None

def source_bundle():
    root=Path.cwd();src=Path(__file__).resolve().parent
    files={p.name:p.read_bytes() for p in sorted(src.iterdir()) if p.suffix in (".cu",".py")}
    code={name:hashlib.sha256(data).hexdigest() for name,data in files.items()}
    fingerprint=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()
    dest=root/"private/source-bundles";dest.mkdir(exist_ok=True)
    target=dest/(fingerprint+".tar.gz")
    if not target.exists():
        with NamedTemporaryFile(dir=dest,suffix=".tmp",delete=False) as handle:
            tmp=Path(handle.name)
        try:
            with tarfile.open(tmp,"w:gz") as tar:
                for name,data in files.items():
                    entry=tarfile.TarInfo("src/"+name);entry.size=len(data)
                    tar.addfile(entry,io.BytesIO(data))
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return fingerprint,code

def begin_controller():
    global controller_source_id
    controller_source_id,_=source_bundle()

def record(out,command=None):
    fingerprint,code=source_bundle()
    binary=None
    if command and Path(command[0]).is_file():binary=digest(Path(command[0]))
    (out/"build.json").write_text(json.dumps(dict(source_id=fingerprint,source_files=code,controller_source_id=controller_source_id,executable_sha256=binary),indent=2))
