"""Create fast-forwardable ablation report refs locally. Publishing is a separate explicit git push."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile
root=Path(__file__).resolve().parents[2]
study=root/"pressure"
def git(*args,input=None,env=None):
    return sp.check_output(["git","-C",str(root),"-c","user.name=H100 Experiments","-c","user.email=h100-experiments@users.noreply.github.com",*args],input=input,env=env)
base=git("rev-parse","HEAD").decode().strip()
if git("branch","--show-current").decode().strip()!="experiment/h100-agent-kv-pressure-phase2":raise RuntimeError("run on the Phase 2 release branch")
for row in json.loads((study/"raw/ports.json").read_text()):
    n=row["number"];branch=f"refs/heads/experiment/h100-agent-kv-pressure-pr{n}"
    old=sp.run(["git","-C",str(root),"rev-parse","--verify","--quiet",branch],capture_output=True)
    previous=old.stdout.decode().strip()
    patch=f"raw/runtime-{n}.patch";digest=hashlib.sha256((study/patch).read_bytes()).hexdigest()
    data=dict(number=n,phase2_base=base,upstream_base=row["base"],upstream_head=row["head"],upstream_merged=row["merged"],
              installed="62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",runtime_patch=patch,sha256=digest,
              reproduction="python3 src/run_ablation.py --rep 0")
    with tempfile.TemporaryDirectory(dir=root) as folder:
        env=dict(os.environ,GIT_INDEX_FILE=str(Path(folder)/"manifest.index"))
        git("read-tree",base,env=env)
        blob=git("hash-object","-w","--stdin",input=(json.dumps(data,indent=2)+"\n").encode()).decode().strip()
        git("update-index","--add","--cacheinfo",f"100644,{blob},pressure/ABLATION.json",env=env)
        tree=git("write-tree",env=env).decode().strip()
        parents=["-p",base]
        if previous and previous!=base:parents+=["-p",previous]
        commit=git("commit-tree",tree,*parents,"-m",f"Select and identify single-GPU runtime ablation for vLLM PR {n}").decode().strip()
        git("update-ref",branch,commit,previous if previous else "0"*40)
        print(n,commit)
