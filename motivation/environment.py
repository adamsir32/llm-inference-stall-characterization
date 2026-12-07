import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
from pathlib import Path

def command(argv):
    try:return subprocess.check_output(argv,stderr=subprocess.STDOUT,text=True).strip()
    except (OSError,subprocess.CalledProcessError) as e:return str(e)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
models={}
for var in ["MODEL","GDN_MODEL"]:
    if var not in os.environ:continue
    d=Path(os.environ[var])
    models[var]={p.name:sha(p) for p in sorted(d.glob("*")) if p.is_file() and (p.name in ("config.json","tokenizer.json","model.safetensors.index.json") or p.suffix==".safetensors")}
packages={}
for lib in ["torch","triton","vllm","sglang","transformers","flashinfer-python","numpy","safetensors","nvidia-cublas","nvidia-cuda-runtime"]:
    try:packages[lib]=md.version(lib)
    except md.PackageNotFoundError:pass
env=dict(platform=platform.platform(),python=platform.python_version(),cpu=command(["lscpu"]),gpu=command(["nvidia-smi","--query-gpu=name,driver_version,memory.total,compute_cap,power.limit,clocks.max.sm,clocks.max.memory","--format=csv"]),ncu=command([os.environ["NCU"],"--version"]),nsys=command([os.environ["NSYS"],"--version"]),packages=packages,models=models,installed={d.metadata["Name"]:d.version for d in md.distributions() if d.metadata.get("Name")})
Path(os.environ["OUT"],"environment.json").write_text(json.dumps(env,indent=2))
