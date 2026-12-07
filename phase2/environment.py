"""Public hardware and version inventory, including hashes of the control paths actually traced."""
import hashlib,json,os, platform,subprocess,sysconfig
from pathlib import Path
import importlib.metadata as md
def cli(*args):return subprocess.check_output(args,text=True).strip()
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
lib=Path(sysconfig.get_paths()['purelib']);base=Path(os.environ['BASE'])
source_files={'vllm':['v1/core/sched/scheduler.py','v1/core/sched/async_scheduler.py','v1/engine/core.py','v1/worker/gpu/model_runner.py','v1/worker/gpu/cudagraph_utils.py','v1/worker/gpu/async_utils.py','v1/kv_offload/cpu/gpu_worker.py','distributed/kv_transfer/kv_connector/v1/offloading/worker.py','distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py','config/vllm.py','model_executor/layers/fused_moe/fused_moe.py'],'sglang':['srt/managers/scheduler.py','srt/server_args.py','srt/model_executor/runner_backend/full_cuda_graph_backend.py']}
out=dict(kernel=platform.release(),machine=platform.machine(),cpu=cli('lscpu','-p=CPU,CORE,NODE'),allowed_cpus=sorted(os.sched_getaffinity(0)),gpu=cli('nvidia-smi','--query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max,power.limit,mig.mode.current','--format=csv'),nsys=cli(os.environ['NSYS'],'--version'),ncu=cli('/usr/local/cuda/bin/ncu','--version').splitlines()[-1],versions={},source_sha256={})
for name,vname in [('vllm','vlatest'),('sglang','sglatest')]:
    env=base/'local'/vname;out['versions'][name]=json.loads(cli(str(env/'bin/python'),'-c','import json,importlib.metadata as m;print(json.dumps({n:m.version(n) for n in ["torch","triton","'+name+'"]}))'))
    root=next((env/'lib').glob('python*/site-packages'))/name
    for rel in source_files[name]:
        p=root/rel
        if p.is_file():out['source_sha256'][name+'/'+rel]=digest(p)
out['models']={}
for fam in ('GRANITE','LLAMA'):
    p=Path(os.environ[fam]);conf=json.loads((p/'config.json').read_text());out['models'][fam]=dict(arch=conf.get('architectures'),layers=conf.get('num_hidden_layers'),config_sha256=digest(p/'config.json'),weights=[{'file':v.name,'bytes':v.stat().st_size} for v in sorted(p.glob('*.safetensors'))])
Path('phase2/raw/environment.json').write_text(json.dumps(out,indent=2))
