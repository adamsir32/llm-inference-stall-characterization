"""Compile and syntax-check a fixed set of actual Python standard library modules."""
import hashlib,sysconfig
from pathlib import Path
files=sorted(Path(sysconfig.get_path('stdlib')).glob('*.py'))[:96]
h=hashlib.sha256()
for p in files:
    src=p.read_bytes();compile(src,p.name,'exec');h.update(src)
print(h.hexdigest())
