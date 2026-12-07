"""Sequential GPU campaign. guard.py checks external occupancy between and during jobs."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('list');a=p.parse_args()
for line in Path(a.list).read_text().splitlines():
    if not line.strip() or line.startswith('#'):continue
    family,mode,kind,b,shapes,tokens=line.split()
    name='_'.join((family,mode,kind,b))
    out=Path('phase2/raw')/name
    if (out/'done.json').exists():continue
    if out.exists() and any(out.iterdir()):
        out.rename(out.with_name(name+'_partial_'+str(time.time_ns())))
    if family.startswith('qwen'):
        mdl=str((Path('local/models')/('Qwen2.5-'+family[4:]+'B')).resolve())
    else:
        mdl=os.environ[{'granite':'GRANITE','llama':'LLAMA','llama13':'LLAMA13','llamafp8':'LLAMA'}[family]]
    base=[os.environ['VP'],'phase2/engine.py','--model',mdl,'--family',family,'--mode',mode,'--kind',kind,'--block',b,'--out',str(out),'--shapes',shapes,'--tokens',tokens]
    if family=='llamafp8':base+=['--quant','fp8']
    if mode in ('cores1','cores4'):
        cores=sorted(os.sched_getaffinity(0));selected=cores[:int(mode[5:])]
        base=['taskset','-c',','.join(map(str,selected))]+base
    if kind in ('node','graph'):
        prefix=str(Path('local/nsys')/name)
        base=[os.environ['NSYS'],'profile','-f','true','-t','cuda,nvtx','-s','none','--cpuctxsw=none','--capture-range=cudaProfilerApi','--capture-range-end=stop','--cuda-graph-trace='+kind,'-o',prefix]+base
    res=subprocess.run(['python3','phase2/guarded.py',name]+base,env=dict(os.environ,OUT=str(out)))
    if res.returncode:print('FAILED:',name,flush=True);continue
    if kind in ('node','graph'):
        subprocess.run([os.environ['NSYS'],'export','-f','true','-t','sqlite','-o',prefix+'.sqlite',prefix+'.nsys-rep'],check=True)
