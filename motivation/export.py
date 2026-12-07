"""Export textual measurements and sanitized logs. Native profiler binaries stay in the run."""
import argparse
import gzip
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import tarfile

def clean(s):
    s=s.replace(str(Path.home()),"$HOME")
    s=re.sub(r"/(?:home|data)/[^/\s,;]+/","/USER/",s)
    def address(match):
        try:ip=ipaddress.IPv4Address(match[0])
        except ValueError:return match[0]
        return "PRIVATE_IP" if ip.is_private and not ip.is_loopback else match[0]
    return re.sub(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])",address,s)
def main():
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("--staging",type=Path,required=True)
    a=p.parse_args();st=a.staging;st.mkdir(parents=True,exist_ok=False)
    raw=Path("phase2/raw")
    audit=[];native={}
    for d in sorted(raw.iterdir()):
        if d.is_dir() and d.name in ("b_fault","b_full"):
            target=st/"raw"/("b_pilot96" if d.name=="b_fault" else "b_pilot384")
            target.mkdir(parents=True)
            for src in (d/"faults.csv",d/"baseline.json"):shutil.copyfile(src,target/src.name)
            continue
        if not d.is_dir() or not d.name.startswith(("d_","c_","environment")):continue
        target=st/"raw"/d.name
        for src in sorted(d.iterdir()):
            if not src.is_file():continue
            if src.suffix in (".ncu-rep",".nsys-rep",".sqlite"):
                with src.open("rb") as f:native[str(src)]=hashlib.file_digest(f,"sha256").hexdigest()
            elif src.suffix in (".csv",".json",".txt"):
                target.mkdir(exist_ok=True,parents=True)
                content=clean(src.read_text(errors="replace"))
                if src.name in ("sass.txt","ncu.csv"):
                    with gzip.GzipFile(str(target/(src.name+".gz")),"wb",mtime=0) as f:f.write(content.encode())
                else:(target/src.name).write_text(content)
    logdir=st/"logs";logdir.mkdir(parents=True,exist_ok=True)
    for log in sorted(Path("local/attempts").glob("*/status.json")):
        state=json.loads(log.read_text())
        label=log.parent.name.rsplit("_",1)[0]
        audit.append(dict(attempt=log.parent.name,start=state["start"],end=state["end"],code=state["code"],interrupted=state["foreign"]))
        s=log.with_name("log.txt")
        if s.exists() and s.stat().st_size:
            with gzip.GzipFile(str(logdir/(log.parent.name+".log.gz")),"wb",mtime=0) as f:f.write(clean(s.read_text(errors="replace")).encode())
    for name in ("availability.log",):
        src=Path("local/attempts")/name
        if src.exists():shutil.copyfile(src,logdir/name)
    for name in ("campaign.tsv","b_final.log","c_correct.log","c_correct_retry.log","gdn_sha.log","confirm.log","c_sg.log","repeat_engines.log","c_numerics.log"):
        src=Path("motivation/logs")/name
        if src.exists():(logdir/name).write_text(clean(src.read_text(errors="replace")))
    (logdir/"attempts.json").write_text(json.dumps(audit,indent=2))
    (logdir/"native_sha256.json").write_text(json.dumps(native,indent=2))
    with tarfile.open(a.archive,"w:gz") as tar:
        for f in sorted(st.rglob("*")):
            if f.is_file():tar.add(f,arcname=str(f.relative_to(st)))
    print(a.archive,a.archive.stat().st_size)
if __name__=="__main__":main()
