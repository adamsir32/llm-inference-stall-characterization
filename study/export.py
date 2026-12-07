"""Copy a read-only H100 snapshot into a new public directory; retain failed attempts."""
import csv,gzip,hashlib,io,json,re,shutil,sys
from pathlib import Path

def digest(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    src,dest=map(Path,sys.argv[1:3]);src=src.resolve();dest=dest.resolve()
    if dest==src or src in dest.parents:raise ValueError('use separate source and destination')
    dest.mkdir(exist_ok=False);raw=dest/'raw';raw.mkdir()
    for p in sorted(src.rglob('*')):
        if not p.is_file():continue
        target=raw/p.relative_to(src);target.parent.mkdir(exist_ok=True,parents=True)
        if p.name=='activities.csv':
            with p.open('rb') as f,target.with_suffix('.csv.gz').open('xb') as out,gzip.GzipFile(filename='',fileobj=out,mode='wb',mtime=0) as z:shutil.copyfileobj(f,z)
        elif p.name=='counters.csv':
            s=p.read_bytes()
            clean=re.sub(rb'(==PROF== Connected to process \d+ \()(/[^)\r\n]+)(\))',rb'\1python\3',s)
            clean=re.sub(rb'/home/[^/\s]+/[^\s,;"]+',b'<local-path>',clean)
            target.write_bytes(clean)
            if clean!=s:(target.parent/'counter_source.sha256').write_text(hashlib.sha256(s).hexdigest()+'\n')
        else:shutil.copyfile(p,target)
    with (dest/'SHA256SUMS').open('x',newline='\n') as f:
        for p in sorted(raw.rglob('*')):
            if p.is_file():f.write(digest(p)+'  study/raw/'+p.relative_to(raw).as_posix()+'\n')
if __name__=='__main__':main()
