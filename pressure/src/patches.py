"""Patch installed Python sources in private worktrees. Import only changed modules in experiment children."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess as sp

root=Path.cwd()
up=root/"upstream"
installed=next((root.parent/"inference_stalls_v1/local/vlatest/lib").glob("python*/site-packages"))
store=root/"private"/"installed-snapshot"
store.mkdir(parents=True,exist_ok=True)
rows=json.loads((up/"pulls.json").read_text())
def git(path,*args,check=True):
    r=sp.run(["git","-c","user.name=KV experiment","-c","user.email=kv@localhost","-C",str(path),*map(str,args)],capture_output=True,text=True)
    if r.returncode and check:raise RuntimeError(r.stderr)
    return r
if not (store/".git").exists():
    git(store,"init","-q")
    for fn in sorted({fn for row in rows for fn in row["files"] if fn.startswith("vllm/")}):
        if (installed/fn).exists():
            (store/fn).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(installed/fn,store/fn)
    git(store,"add",".");git(store,"commit","-qm","Installed wheel 0.34.0 g62d4bc3c7 source subset")
for row in rows:
    pr=row["number"];branch=f"experiment/pr-{pr}"
    overlay=root/"private"/f"pr-{pr}"
    if not overlay.exists():git(store,"worktree","add","-b",branch,str(overlay),"HEAD")
    patch=up/f"{pr}.patch"
    check=git(store,"apply","--check","--include=vllm/*",patch,check=False)
    row.update(applies=check.returncode==0,check=check.stderr,branch=branch)
    if row["applies"] and git(overlay,"rev-parse","HEAD").stdout==git(store,"rev-parse","HEAD").stdout:
        git(overlay,"apply","--include=vllm/*",patch)
        git(overlay,"add",".");git(overlay,"commit","-qm",f"Apply upstream runtime changes for PR {pr}")
    row["source_commit"]=git(overlay,"rev-parse","HEAD").stdout.strip()
    row["installed_hashes"]={f:hashlib.sha256((installed/f).read_bytes()).hexdigest() for f in row["files"] if f.startswith("vllm/") and (installed/f).is_file()}
(root/"raw"/"compatibility.json").write_text(json.dumps(rows,indent=2)+"\n")
