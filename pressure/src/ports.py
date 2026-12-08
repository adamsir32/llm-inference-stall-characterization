"""Single-rank adaptations of two conflicting upstream files, keeping the wheel's CPU backend and Tiering spec."""
import difflib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp

root=Path.cwd()
site=next((root.parent/"inference_stalls_v1/local/vlatest/lib").glob("python*/site-packages"))
rows=json.loads((root/"raw/merges.json").read_text())
for row in rows:
    n=row["number"];work=root/f"private/pr-{n}"
    if n in (70741,66511):
        p="vllm/v1/kv_offload/cpu/gpu_worker.py"
        base=root/f"upstream/versions/{n}/base"/p;head=root/f"upstream/versions/{n}/head"/p
        merge=sp.run(["git","merge-file","-p",str(site/p),str(base),str(head)],capture_output=True)
        if merge.returncode!=1:raise RuntimeError(f"unexpected conflicts on {n}")
        block=re.compile(r"^<<<<<<< .*?\n(.*?)^=======\n(.*?)^>>>>>>> .*?\n",re.M|re.S)
        def select(m):
            if n==70741:
                assert "dataclass, field" in m[2] and "from collections.abc" in m[1]
                return m[2]
            assert m[1].strip()=="):" and "enable_load_path_autotune" in m[2]
            return "        enable_load_path_autotune: bool = True,\n        run_autotune=None,\n    ):\n        assert not (enable_load_path_autotune and canonical_layout)\n"
        code,count=block.subn(select,merge.stdout.decode())
        assert count==1
        if n==66511 and "from collections.abc import Callable" not in code:
            code=code.replace("from collections.abc import ","from collections.abc import Callable, ",1)
        (work/p).write_text(code)
        active=[p]+(["vllm/envs.py"] if n==70741 else ["vllm/v1/kv_offload/cpu/load_path_autotune.py","vllm/v1/kv_offload/cpu/swap_blocks_triton.py"])
        dest=root/f"private/import-{n}/vllm"
        if not dest.exists():shutil.copytree(site/"vllm",dest,copy_function=os.symlink,ignore=shutil.ignore_patterns("__pycache__"))
        for file in active:
            t=dest.parent/file
            if t.is_symlink():t.unlink()
            shutil.copyfile(work/file,t)
        sp.run(["git","-C",str(work),"add","--",*active],check=True)
        sp.run(["git","-c","user.name=KV experiment","-c","user.email=kv@localhost","-C",str(work),"commit","-qm","Adapt single-GPU direct-layout runtime subset"],check=False)
        row["ported_files"]=active
    rev=sp.check_output(["git","-C",str(work),"rev-parse","HEAD"],text=True).strip()
    row["port_commit"]=rev
    base_sha=sp.check_output(["git","-C",str(work),"rev-list","--max-parents=0","HEAD"],text=True).strip()
    (root/f"raw/runtime-{n}.patch").write_bytes(sp.check_output(["git","-C",str(work),"diff",base_sha,rev]))
(root/"raw/ports.json").write_text(json.dumps(rows,indent=2)+"\n")
