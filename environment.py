"""Export model configuration hashes, wheel versions, hardware and redacted attempt logs."""
from pathlib import Path
import os,sys,subprocess,hashlib,json,csv,re
root=Path('results')
def sh(*argv):
    return subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True).stdout.strip()
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
env={'system':sh('uname','-srmo'),'gpu':sh('nvidia-smi','--query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max,power.limit,mig.mode.current','--format=csv'),'perf_event_paranoid':Path('/proc/sys/kernel/perf_event_paranoid').read_text().strip(),'cpu':next(x.split(':')[-1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'nsys':sh('/usr/local/cuda/bin/nsys','--version'),'ncu':sh('/usr/local/cuda/bin/ncu','--version').splitlines()[-1],'models':{},'environments':{}}
for k in ['LLAMA','GRANITE']:
    d=Path(os.environ[k]);config=json.loads((d/'config.json').read_text())
    env['models'][k]={'arch':config.get('architectures'),'layers':config.get('num_hidden_layers'),'dtype':config.get('torch_dtype'),'config_sha256':digest(d/'config.json'),'shards':{p.name:p.stat().st_size for p in sorted(d.glob('*.safetensors'))}}
for name,inter in [('vllm_011',os.environ['PY']),('vllm_latest','local/vlatest/bin/python'),('sglang','local/sglatest/bin/python')]:
    if not Path(inter).exists():continue
    env['environments'][name]=json.loads(sh(inter,'-c',"""import importlib.metadata as m,json,platform;wanted={'vllm','sglang','sglang-kernel','torch','transformers','xgrammar','triton','flashinfer-python','nvidia-cuda-runtime','nvidia-cuda-runtime-cu12'};print(json.dumps({'python':platform.python_version(),**{d.metadata['Name']:d.version for d in m.distributions() if d.metadata['Name'] and d.metadata['Name'].lower() in wanted}}))"""))
env['cpu_ram_KiB']=int(Path('/proc/meminfo').read_text().splitlines()[0].split()[1])
(root/'environment.json').write_text(json.dumps(env,indent=2))
records=[]
for p in sorted(Path('local/attempts').glob('*/status.json')):
    d=json.loads(p.read_text());id=p.parent.name
    logs=(p.parent/'log.txt').read_text(errors='replace').splitlines()
    suffix=id.rsplit('_',1)[0];sv=Path('local',suffix+'.server.log')
    if sv.exists():logs+=sv.read_text(errors='replace').splitlines()
    failure=''
    if d['code']!=0:
        lines=[l for l in logs if re.search(r'(Error:|Exception:|error:|LaunchFailed)',l)]
        if lines:failure=lines[-1][-430:]
        failure=re.sub(r'/(?:home|data)/[^\s\x27\x22:,)]*','<path>',failure)
    records.append(dict(attempt=id,**d,failure=failure))
with (root/'attempts.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
sg_path=Path(sh('local/sglatest/bin/python','-c',"import importlib.util;print(importlib.util.find_spec('sglang').submodule_search_locations[0])"))
for f in ['srt/managers/scheduler.py','srt/managers/tokenizer_manager.py','srt/server_args.py']:
    if (sg_path/f).is_file():env.setdefault('source_sha256',{}).setdefault('sglang',{})[f]=digest(sg_path/f)
for name,py in [('legacy',os.environ['PY']),('new','local/vlatest/bin/python')]:
    path=Path(sh(py,'-c',"import importlib.util;print(importlib.util.find_spec('vllm').submodule_search_locations[0])"))
    for file in ['v1/engine/core.py','v1/engine/core_client.py','v1/core/sched/scheduler.py','v1/core/kv_cache_manager.py']:
        p=path/file
        if p.is_file():env.setdefault('source_sha256',{}).setdefault(name,{})[file]=digest(p)
(root/'environment.json').write_text(json.dumps(env,indent=2))
