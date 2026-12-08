"""Verify SHA-256 for the archive and every public payload before exposing the run to analysis."""
import hashlib
import json
from pathlib import Path
import tarfile

root=Path(__file__).resolve().parents[1];raw=root/"raw"
catalog=json.loads((raw/"catalog.json").read_text())
for row in catalog:
    archive=raw/"archives"/row["file"]
    actual=hashlib.file_digest(archive.open("rb"),"sha256").hexdigest()
    if actual!=row["sha256"]:raise ValueError(archive)
    tag=archive.name[:-7]
    label,stamp=tag.rsplit("_",1)
    # Windows path lengths cannot accommodate a full condition label plus nested agent output.
    folder=raw/"unpacked"/(label.split("-")[0]+"-"+stamp)
    folder.mkdir(parents=True,exist_ok=True)
    (folder/".condition.json").write_text(json.dumps({"label":label,"stamp":stamp}))
    marker=folder/".verified"
    if marker.exists() and marker.read_text()==actual:continue
    with tarfile.open(archive) as tar:
        manifest=json.load(tar.extractfile("manifest.json"))
        for path,_,_,n,expected in manifest:
            target=(folder/path).resolve()
            if folder.resolve() not in target.parents:raise ValueError(path)
            data=tar.extractfile(path).read()
            if len(data)!=n or hashlib.sha256(data).hexdigest()!=expected:raise ValueError(path)
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    marker.write_text(actual)
print("verified archives",len(catalog))
