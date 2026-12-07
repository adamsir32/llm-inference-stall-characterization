"""Create a small public audit without publishing personal paths or other users' commands."""
import csv,hashlib,json,re
from pathlib import Path
out=Path('phase2/raw');rows=[]
for item in sorted(Path('local/attempts').glob('*/status.json')):
    run=item.parent;st=json.loads(item.read_text());log=run/'log.txt';text=log.read_text(errors='replace')
    errors=[line.split(': ',1)[-1][:250] for line in text.splitlines() if re.search(r'(RuntimeError|AssertionError|ValueError|ImportError|ModuleNotFoundError|NotImplementedError|TypeError|AttributeError|FileNotFoundError):',line)]
    reason=errors[-1] if errors else ''
    if not reason and 'Segfault encountered' in text:
        hit=re.search(r' in (cu[A-Z][a-zA-Z0-9_]+)',text)
        reason='profiler process segfault'+(' near '+hit.group(1) if hit else '')
    if not reason and 'ERR_NVGPUCTRPERM' in text:reason='GPU counter permissions unavailable'
    reason=re.sub(r'/(home|data|mnt)/\S+','<path>',reason)
    rows.append(dict(attempt=run.name,start=st['start'],end=st['end'],code=st['code'],foreign=bool(st['foreign']),log_sha=hashlib.sha256(log.read_bytes()).hexdigest(),reason=reason,dropped=next(iter(re.findall(r'CUPTI dropped records: (\d+)',text)),''),jit_during_inference=text.count('kernel JIT compilation during inference'),missing_tuned_config='Performance might be sub-optimal' in text))
with (out/'attempts.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
