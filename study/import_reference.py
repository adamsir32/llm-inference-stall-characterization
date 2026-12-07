"""Import the named DSA commit's counter exports; other historical data are in the parent commit."""
import hashlib,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(sys.argv[1]).resolve();commit='dc2655d9b2aeead8957b7777ca7937a2b56295fc'
out=Path('study/reference/dsa');out.mkdir(parents=True,exist_ok=True);record=[]
def get(path):
    return subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'-C',str(ROOT),'show',commit+':'+path])
files=['reuse/tables/hardware.csv','reuse/tables/ceiling.csv','reuse/tables/anchor.csv']
for d in ('ncu','tma','tma_repeat1','tma_repeat2'):
    files.extend(p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'reuse/raw'/d).glob('*.csv')))
for path in files:
    contents=get(path);dst=out/path.removeprefix('reuse/')
    dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(contents)
    record.append(dict(path=path,sha256=hashlib.sha256(contents).hexdigest()))
(out/'source.json').write_text(json.dumps(dict(repository='https://github.com/adamsir32/agent-cpu-gpu-dag-phase1',commit=commit,files=record),indent=2))
