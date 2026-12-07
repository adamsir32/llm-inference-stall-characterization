"""Download public Qwen checkpoints and record pinned revisions and weight integrity."""
import hashlib,json,os,subprocess,time
from pathlib import Path
base=os.environ.get('HF_ENDPOINT','https://huggingface.co').rstrip('/')
def curl(url,dest):
    subprocess.run(['curl','--fail','--silent','--show-error','--location','--connect-timeout','15','--max-time','600','--retry','2',url,'-o',str(dest)],check=True)
manifest=[]
for size in ['0.5','1.5']:
    name=f'Qwen/Qwen2.5-{size}B';dest=Path('local/models')/name.split('/')[1];dest.mkdir(parents=True,exist_ok=True)
    lock=os.environ.get('P2_DENSE_LOCK')
    if lock:
        files=[r for r in json.loads(Path(lock).read_text()) if r['model']==name]
        assert files and len({r['revision'] for r in files})==1
        rev=files[0]['revision']
        m={'siblings':[dict(rfilename=r['file'],size=r['size'],lfs={'sha256':r['sha256']}) for r in files]}
    else:
        metadata=dest/'manifest.json';curl(f'{base}/api/models/{name}?blobs=true',metadata)
        m=json.loads(metadata.read_text());rev=m['sha']
    for e in m['siblings']:
        f=e['rfilename']
        if '/' in f or not f.endswith(('.json','.safetensors','.txt')):continue
        out=dest/f
        if not out.is_file():
            temp=out.with_suffix(out.suffix+'.part')
            try:curl(f'{base}/{name}/resolve/{rev}/{f}',temp)
            except subprocess.CalledProcessError:
                if not e.get('lfs',{}).get('sha256'):raise
                curl(f'{base}/{name}/resolve/main/{f}',temp)
            temp.rename(out)
        with out.open('rb') as data:digest=hashlib.file_digest(data,'sha256').hexdigest()
        assert out.stat().st_size==e.get('size',out.stat().st_size)
        assert e.get('lfs',{}).get('sha256',digest)==digest
        manifest.append(dict(model=name,revision=rev,file=f,size=out.stat().st_size,sha256=digest))
    Path('phase2/raw/dense_checkpoints.json').write_text(json.dumps(manifest,indent=2))
