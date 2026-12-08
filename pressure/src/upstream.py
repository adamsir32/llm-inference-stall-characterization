"""Freeze public PR metadata and per-file unified diffs for compatibility testing."""
import hashlib
import json
from pathlib import Path
import urllib.request

out=Path(__file__).resolve().parents[1]/"upstream"
out.mkdir(exist_ok=True)
rows=[]
for number in (65519,66511,69923,70741):
    url=f"https://api.github.com/repos/vllm-project/vllm/pulls/{number}"
    def read(suffix):
        req=urllib.request.Request(url+suffix,headers={"User-Agent":"kv-pressure-experiment"})
        return json.load(urllib.request.urlopen(req,timeout=40))
    info=read("")
    files=read("/files?per_page=100")
    rows.append(dict(number=number,title=info["title"],state=info["state"],merged=info["merged"],merged_at=info["merged_at"],
                     base=info["base"]["sha"],head=info["head"]["sha"],url=info["html_url"],
                     files=[f["filename"] for f in files]))
    patches=[]
    for f in files:
        if "patch" in f and f["status"] in ("modified","added"):
            path=f["filename"]
            patches.extend(["diff --git a/"+path+" b/"+path,"--- "+("a/"+path if f["status"]=="modified" else "/dev/null"),"+++ b/"+path,f["patch"]])
    (out/f"{number}.patch").write_bytes(("\n".join(patches)+"\n").encode())
(out/"pulls.json").write_text(json.dumps(rows,indent=2)+"\n")
