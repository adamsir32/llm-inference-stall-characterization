"""Share original timestamped performance events; leave environment and filesystem metadata on the host."""
import csv,gzip,hashlib,json,os,sys
from pathlib import Path
for out in sorted(Path('results').glob('*profile*')):
    prof=Path('local')/('kineto_'+out.name)
    if not (out/'anchors.json').exists():continue
    a=json.loads((out/'anchors.json').read_text())
    offset=round(sum(w-p for p,w,e in a)/len(a))
    files=list(prof.rglob('*.json.gz'))+list(prof.rglob('*.json'));manifest=[];count=0
    with gzip.open(out/'kineto.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow('file pid tid category name mono_start_ns mono_end_ns correlation stream grid block'.split())
        for idx,path in enumerate(files):
            with (gzip.open if path.suffix=='.gz' else open)(path,'rt') as inp:
                d=json.load(inp)
            if not isinstance(d,dict) or 'traceEvents' not in d:continue
            base=d.get('baseTimeNanoseconds',0);n=0
            for ev in d['traceEvents']:
                cat=ev.get('cat','')
                if cat not in ('cuda_runtime','cuda_driver','kernel','gpu_memcpy','gpu_memset','cpu_op','user_annotation','gpu_user_annotation','cuda_sync') or ev.get('ph')!='X':continue
                s=base+round(ev['ts']*1000)-offset;e=s+round(ev.get('dur',0)*1000)
                ar=ev.get('args',{});nm=ev.get('name','').replace(str(Path.cwd()),'<workspace>')
                if nm.startswith('/'):nm=Path(nm).name
                w.writerow([idx,ev.get('pid'),ev.get('tid'),cat,nm,s,e,ar.get('correlation',''),ar.get('stream',''),ar.get('grid',''),ar.get('block','')]);n+=1
            count+=n
            with path.open('rb') as raw:h=hashlib.file_digest(raw,'sha256').hexdigest()
            manifest.append(dict(index=idx,sha256=h,base_time_ns=base,events=n,cuda=d.get('cuda_runtime_version'),cupti=d.get('cupti_version')))
    if count:(out/'kineto_sources.json').write_text(json.dumps(manifest,indent=2))
    print(out.name,count,flush=True)
