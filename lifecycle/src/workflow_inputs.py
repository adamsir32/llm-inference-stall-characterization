"""Archive versioned workflow source, fixture and six public tasks; leave the full corpus and weights external."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("template",type=Path);p.add_argument("output",type=Path)
a=p.parse_args();src=a.source.resolve()
files={}
def choose(name):
    path=src/name
    if not path.exists():raise FileNotFoundError(path)
    for f in sorted(path.rglob("*")) if path.is_dir() else [path]:
        if not f.is_file() or f.is_symlink() or "__pycache__" in f.parts:continue
        rel=f.relative_to(src)
        if f.suffix in (".pyc",".pyo") or any(k.startswith(".") for k in rel.parts):continue
        files[rel.as_posix()]=f.read_bytes()
for name in ["study_trace.py","agents/workload.py","agents/tree_hooks.py","agents/frozen.py","agents/build_corpus.py","agents/tasks.json",
             "agents/source_revision.txt","agents/corpus_manifest.json","agents/vendor/LICENSE","agents/vendor/src/agents/ReAct",
             "agents/vendor/src/agents/LATS/hotpotqa","agents/vendor/src/agents/LATS/configs/hotpotqa","agents/vendor/src/agents/LATS/model_client.py","agents/vendor/src/agents/LATS/__init__.py",
             "agents/vendor/src/tools","agents/vendor/src/utils.py","coding/src/run_agent.py","coding/src/fixture.py","coding/fixture",
             "coding/vendor/upstream/LICENSE.md","coding/vendor/upstream/src/minisweagent","coding/vendor/upstream/pyproject.toml"]:
    choose(name)
for name in ["agents/vendor/src/agents/__init__.py","agents/vendor/src/__init__.py"]:
    if (src/name).is_file():choose(name)
files["chat-template.jinja"]=a.template.read_bytes()
files["ORIGINS.txt"]=("HotpotQA by Yang et al. (2018), distractor development split. https://hotpotqa.github.io/\n"
                      "Dataset CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/\n"
                      "ReAct / LATS vendored upstream by VIA-Research, under the included MIT license.\n"
                      "Mini-SWE-Agent by SWE-agent, under the included MIT license. https://github.com/SWE-agent/mini-swe-agent\n").encode()
files["SHA256.json"]=json.dumps({k:hashlib.sha256(v).hexdigest() for k,v in sorted(files.items())},indent=2).encode()
with a.output.open("xb") as f,gzip.GzipFile(fileobj=f,filename="",mode="wb",mtime=0) as z,tarfile.open(fileobj=z,mode="w|") as out:
    for name,data in sorted(files.items()):
        info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o644;out.addfile(info,io.BytesIO(data))
print(len(files),"files",a.output.stat().st_size,"compressed bytes")
