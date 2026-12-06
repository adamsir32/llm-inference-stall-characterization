"""Pin the installed distributions in the dependency closure of the measured engines."""
import importlib.metadata as md, json,sys
from pathlib import Path
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
label=sys.argv[1]
installed={canonicalize_name(d.metadata['Name']):d for d in md.distributions() if d.metadata.get('Name')}
start=['sglang' if label=='sglang' else 'vllm','requests','nvidia-ml-py','ninja','pip','setuptools','wheel','torch','flashinfer-python','xgrammar','sglang-kernel','triton']
pending=list(start);seen={}
while pending:
    name=canonicalize_name(pending.pop())
    if name in seen or name not in installed:continue
    d=installed[name];seen[name]=d.version
    for req in d.requires or ():
        r=Requirement(req)
        if r.marker is None or r.marker.evaluate():pending.append(r.name)
path=Path('results/software');path.mkdir(exist_ok=True)
(path/(label+'.txt')).write_text(''.join(f'{k}=={v}\n' for k,v in sorted(seen.items())))
