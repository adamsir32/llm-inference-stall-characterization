"""Test the immutable PR merge on the installed distribution; record conflicts before selecting runtime subsets."""
import json
import os
from pathlib import Path
import shutil
import subprocess as sp

root=Path.cwd()
store=root/"private"/"installed-snapshot"
raw=root/"raw"
rows=json.loads((raw/"compatibility.json").read_text())
site=next((root.parent/"inference_stalls_v1/local/vlatest/lib").glob("python*/site-packages"))
for row in rows:
    pr=row["number"]
    work=root/f"private/pr-{pr}"
    status={}
    active=[]
    if not row["applies"]:
        for path in row["files"]:
            if not path.startswith("vllm/"):continue
            folder=root/f"upstream/versions/{pr}"
            head=folder/"head"/path;base=folder/"base"/path;installed=site/path
            if not base.exists() or not head.exists():raise FileNotFoundError(path)
            target=work/path
            if not installed.exists() and not base.stat().st_size:
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(head,target);status[path]="new"
            elif installed.exists():
                merge=sp.run(["git","merge-file","-p",str(installed),str(base),str(head)],capture_output=True)
                status[path]="clean" if merge.returncode==0 else f"conflicts:{merge.returncode}"
                if not merge.returncode:target.write_bytes(merge.stdout)
            else:status[path]="missing"
        active=[p for p,s in status.items() if s in ("clean","new")]
        required={p for p in status if pr!=69923 or p.endswith(("worker/gpu/model_runner.py","worker/gpu/buffer_utils.py"))}
        ok=all(p in active for p in required)
        row["three_way"]=status;row["usable_runtime_subset"]=ok
        if ok:
            sp.run(["git","-C",str(work),"add","."],check=True)
            sp.run(["git","-c","user.name=KV experiment","-c","user.email=kv@localhost","-C",str(work),"commit","-qm","Adapt clean upstream hunks to installed wheel"],check=False)
    else:ok=True;active=[p for p in row["files"] if p.startswith("vllm/")]
    if ok:
        dest=root/f"private/import-{pr}/vllm"
        if not dest.exists():shutil.copytree(site/"vllm",dest,copy_function=os.symlink,ignore=shutil.ignore_patterns("__pycache__"))
        for p in active:
            destfile=dest.parent/p
            if destfile.is_symlink():destfile.unlink()
            destfile.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(work/p,destfile)
    row["source_commit"]=sp.check_output(["git","-C",str(work),"rev-parse","HEAD"],text=True).strip()
(raw/"merges.json").write_text(json.dumps(rows,indent=2)+"\n")
