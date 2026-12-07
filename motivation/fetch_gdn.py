"""Fetch the pinned public Qwen checkpoint in independently retriable ranges, verify its LFS digest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import subprocess
import time

REV="2fc06364715b967f1860aea9cf38778875588b17"
URL=f"https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/{REV}/"
WEIGHT="model.safetensors-00001-of-00001.safetensors"
TOTAL=1746942600
SHA="04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
META=["config.json","model.safetensors.index.json","tokenizer.json","tokenizer_config.json","preprocessor_config.json","video_preprocessor_config.json","chat_template.jinja"]
def fetch(dst,seed_dir):
    dst.mkdir(parents=True,exist_ok=True)
    for name in META:
        path=dst/name
        if seed_dir and (seed_dir/name).is_file():shutil.copyfile(seed_dir/name,path)
        else:subprocess.run(["curl","-fLsS","--retry","3","--retry-all-errors",URL+name,"-o",str(path)],check=True)
    def part(start):
        end=min(TOTAL,start+(32<<20))-1
        p=dst/f"part-{start}"
        if p.exists() and p.stat().st_size==end-start+1:return p
        if seed_dir and (seed_dir/WEIGHT).is_file() and (seed_dir/WEIGHT).stat().st_size>end:
            with (seed_dir/WEIGHT).open("rb") as src:
                src.seek(start);p.write_bytes(src.read(end-start+1))
        else:
            for attempt in range(5):
                rc=subprocess.run(["curl","-fLsS","--max-time","220","--range",f"{start}-{end}",URL+WEIGHT+f"?part={start}","-o",str(p)]).returncode
                if rc==0 and p.stat().st_size==end-start+1:break
                time.sleep(attempt+1)
        if p.stat().st_size!=end-start+1:raise IOError(f"incomplete byte range {start}-{end}")
        return p
    with ThreadPoolExecutor(max_workers=6) as ex:parts=list(ex.map(part,range(0,TOTAL,32<<20)))
    digest=hashlib.sha256()
    with (dst/(WEIGHT+".partial")).open("wb") as out:
        for p in parts:
            b=p.read_bytes();out.write(b);digest.update(b)
    if digest.hexdigest()!=SHA:raise IOError("Model digest differs from pinned LFS OID")
    (dst/(WEIGHT+".partial")).replace(dst/WEIGHT)
    for p in parts:p.unlink()
    print("Verified",SHA,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("destination",type=Path);p.add_argument("--seed-dir",type=Path)
    a=p.parse_args();fetch(a.destination,a.seed_dir)
