"""Record hardware, model dimensions, and the hot installed source files without machine paths."""
import csv,hashlib,importlib.metadata as m,json,os,platform,subprocess,sysconfig
from pathlib import Path
out=Path('phase2/raw');out.mkdir(exist_ok=True,parents=True)
def cmd(args):return subprocess.run(args,capture_output=True,text=True).stdout.strip()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
pkg=Path(sysconfig.get_paths()['purelib'])/'vllm'
paths=['model_executor/layers/fused_moe/fused_moe.py','model_executor/layers/linear.py','model_executor/layers/quantization/fp8.py','v1/worker/gpu/model_runner.py','v1/core/kv_cache_manager.py','v1/attention/backends/flash_attn.py','v1/core/sched/scheduler.py']
dynamic={}
for pp in paths:
    p=pkg/pp
    if p.exists():
        terms=['def fused_moe_kernel(','if pid_m * BLOCK_SIZE_M','def try_get_optimal_moe_config','def _prepare_expert_assignment','use_cascade','cascade_attention','num_tokens_post_padded','def get_block_ids','def execute_model','def apply','def schedule(']
        dynamic[pp]=dict(sha256=sha(p),landmarks=[(i,line.strip()[:120]) for i,line in enumerate(p.read_text().splitlines(),1) if any(x in line for x in terms)][:45])
meta=dict(kernel=platform.release(),cpu=cmd(['lscpu','-J']),gpu=cmd(['nvidia-smi','--query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max,power.limit,mig.mode.current,clocks.max.memory,clocks.max.sm','--format=csv']),ncu=cmd(['/usr/local/cuda/bin/ncu','--version']),nsys=cmd(['/usr/local/cuda/bin/nsys','--version']),models={m:sha(Path(os.environ[k])/'config.json') for m,k in [('granite','GRANITE'),('llama','LLAMA')]},packages={},sources=dynamic)
for name in ['torch','vllm','triton','flashinfer-python','nvidia-cuda-cupti','transformers']:
    try:meta['packages'][name]=m.version(name)
    except m.PackageNotFoundError:pass
meta['cpu']={i['field']:i['data'] for i in json.loads(meta['cpu'])['lscpu'] if i['field'] in ['Model name:','CPU(s):','Socket(s):','NUMA node(s):','Architecture:']}
isolated=Path('local/ncu13-tool/installed/opt/nvidia/nsight-compute/2025.3.1/ncu')
if isolated.is_file():
    meta['range_ncu']=cmd([str(isolated),'--version'])
    stamp=Path('local/ncu13-tool/SOURCE.sha')
    if stamp.is_file():meta['range_ncu_deb_sha256']=stamp.read_text().split()[0]
(out/'environment.json').write_text(json.dumps(meta,indent=2))
