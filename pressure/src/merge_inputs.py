"""Fetch two immutable upstream versions for three-way compatibility checks."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import urllib.request
import urllib.error

out=Path(__file__).resolve().parents[1]/"upstream"
def download(job):
    pr,side,rev,path=job
    req=urllib.request.Request(f"https://raw.githubusercontent.com/vllm-project/vllm/{rev}/{path}",headers={"User-Agent":"kv-pressure-study"})
    try:data=urllib.request.urlopen(req,timeout=40).read()
    except urllib.error.HTTPError as err:
        if err.code!=404:raise
        data=b""
    dest=out/"versions"/str(pr)/side/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
    return {"pr":pr,"side":side,"revision":rev,"file":path,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}
rows=json.loads((out/"pulls.json").read_text())
jobs=[(r["number"],s,r[s],p) for r in rows if r["number"]!=65519 for s in ("base","head") for p in r["files"] if p.startswith("vllm/")]
with cf.ThreadPoolExecutor(6) as pool:records=list(pool.map(download,jobs))
(out/"source_fingerprints.json").write_text(json.dumps(records,indent=2)+"\n")
