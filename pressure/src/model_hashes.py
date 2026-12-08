import hashlib
import json
import os
from pathlib import Path
root=Path(os.getenv("LLAMA","/data/zhiyuan/llama-3.1-8b"))
files=sorted(p for p in root.iterdir() if p.suffix in (".json",".safetensors") and p.is_file())
result={}
for p in files:
    with p.open("rb") as f:
        result[p.name]=dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(f,"sha256").hexdigest())
(Path.cwd()/"raw/model-hashes.json").write_text(json.dumps(result,indent=2)+"\n")
