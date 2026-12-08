"""Package or restore public measured runs with per-file SHA-256 checks."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

p=argparse.ArgumentParser();p.add_argument("action",choices=["pack","unpack"])
p.add_argument("--raw",type=Path,default=Path("raw"))
a=p.parse_args();root=a.raw.resolve();bundle=root/"suites";bundle.mkdir(exist_ok=True)
manifest={r["file"]:r["public_sha256"] for r in json.loads((root/"manifest.json").read_text(encoding="utf8"))}
def verified(file):
    key=file.relative_to(root).as_posix()
    if hashlib.sha256(file.read_bytes()).hexdigest()!=manifest[key]:
        raise ValueError("Public measurement differs from manifest: "+key)
if a.action=="pack":
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not any(d.glob("*/done.json")):continue
        dest=bundle/(d.name+".tar.gz")
        files=[root/name for name in sorted(manifest) if name.split("/")[0]==d.name]
        if not files:raise ValueError(d)
        with dest.open("wb") as stream,gzip.GzipFile(fileobj=stream,filename="",mode="wb",mtime=0) as zipped,tarfile.open(fileobj=zipped,mode="w|") as out:
            for f in files:
                verified(f)
                info=tarfile.TarInfo(f.relative_to(root).as_posix());info.size=f.stat().st_size;info.mode=0o644
                with f.open("rb") as data:out.addfile(info,data)
        print(dest.name,len(files),dest.stat().st_size)
else:
    for f in sorted(bundle.glob("*.tar.gz")):
        with tarfile.open(f,"r:gz") as inp:
            for item in inp:
                t=(root/item.name).resolve()
                if not item.isfile() or not t.is_relative_to(root) or item.name not in manifest:
                    raise ValueError(item.name)
                if t.exists():verified(t);continue
                t.parent.mkdir(exist_ok=True,parents=True)
                with inp.extractfile(item) as data,t.open("xb") as out:shutil.copyfileobj(data,out)
                verified(t)
