"""Build the optional profiler within its dedicated run and then replace the wrapper process."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path.cwd()
which,rep,folder=sys.argv[1:4];out=Path(folder)
src=Path(__file__).resolve().parent
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
binary=root/"private/bin/arb-prof"
sources={n:sha(src/n) for n in ("arbitration.cu","profile_arbitration.cu")}
stamp=binary.with_suffix(".json")
if not binary.exists() or not stamp.exists() or json.loads(stamp.read_text())!=sources:
    subprocess.run(["/usr/local/cuda/bin/nvcc","-std=c++17","-O3","-arch=sm_90",str(src/"profile_arbitration.cu"),"-L/usr/local/cuda/lib64/stubs","-lcuda","-ldl","-o",str(binary)],check=True)
    stamp.write_text(json.dumps(sources))
(out/"profile-build.json").write_text(json.dumps(dict(sources=sources,executable_sha256=sha(binary))))
if which=="direct":
    lib=root.parent/"stall_phase2_20261207/local/collector13.so"
    os.execv(binary,[str(binary),rep,str(out),str(lib)])
if which=="nsys":
    exe="/usr/local/cuda/bin/nsys"
    os.execv(exe,[exe,"profile","--sample=none","--cpuctxsw=none","--trace=cuda,nvtx","-o",str(out/"arb"),str(binary),rep,str(out)])
raise ValueError(which)
