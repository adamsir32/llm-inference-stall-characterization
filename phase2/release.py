"""Build a public export in a new directory, reading the source snapshot without changes."""
import argparse
import gzip
import hashlib
import re
import shutil
from pathlib import Path

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path,help='read-only raw snapshot')
    parser.add_argument('destination',type=Path,help='new directory to contain raw and SHA256SUMS')
    parser.add_argument('--audit',type=Path,required=True,help='CSV produced by audit_runs.py')
    a=parser.parse_args()
    src=a.source.resolve()
    dest=a.destination.resolve()
    if src==dest or src in dest.parents:raise ValueError('destination must be separate from source')
    dest.mkdir(exist_ok=False)
    raw=dest/'raw';raw.mkdir()
    for p in sorted(src.rglob('*')):
        if not p.is_file() or p.name in ('arm','attempts.csv'):continue
        target=raw/p.relative_to(src);target.parent.mkdir(exist_ok=True,parents=True)
        if p.name in ('activities.csv','clone_map.csv','cta_marks.csv'):
            target=target.with_suffix('.csv.gz')
            with p.open('rb') as f,target.open('xb') as g,gzip.GzipFile(fileobj=g,mode='wb',mtime=0) as z:shutil.copyfileobj(f,z)
            with gzip.open(target,'rb') as z:assert hashlib.file_digest(z,'sha256').hexdigest()==sha(p)
        elif p.name=='counters.csv':
            old=p.read_bytes()
            public=re.sub(br'(==PROF== Connected to process \d+ \()(/[^)\r\n]+)(\))',br'\1python\3',old)
            if public!=old:(target.parent/'counter_source.sha256').write_text(hashlib.sha256(old).hexdigest()+'\n')
            target.write_bytes(public)
        else:shutil.copyfile(p,target)
    shutil.copyfile(a.audit,raw/'attempts.csv')
    with (dest/'SHA256SUMS').open('x',encoding='ascii',newline='\n') as f:
        for p in sorted(raw.rglob('*')):
            if p.is_file():f.write(sha(p)+'  phase2/raw/'+p.relative_to(raw).as_posix()+'\n')
if __name__=='__main__':main()
