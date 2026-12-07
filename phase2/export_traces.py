"""Export lossless timing columns and graph-clone identifiers without profiler machine metadata."""
import csv,gzip,hashlib,json,sqlite3
from pathlib import Path
R=Path('phase2/raw')
def write(path,cols,rows):
    with gzip.open(path,'wt',newline='') as f:
        w=csv.writer(f);w.writerow(cols);w.writerows(rows)
def export(p):
    out=R/p.stem;out.mkdir(parents=True,exist_ok=True)
    with p.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
    source=out/'nsys_source.json'
    if source.is_file():
        original=json.loads(source.read_text())
        if original['original_sha256']!=sha:raise RuntimeError('source changed, use a new run ID: '+p.stem)
        eventfile=out/'nsys.csv.gz'
        if eventfile.is_file():
            with gzip.open(eventfile,'rt',newline='') as f:header=next(csv.reader(f),[])
            if 'dynamic_smem' in header:return
    d=sqlite3.connect('file:'+p.as_posix()+'?mode=ro',uri=True)
    tabs={r[0] for r in d.execute("select name from sqlite_master where type='table'")}
    names=dict(d.execute('select id,value from StringIds'))
    records=[];symbols={}
    for typ,t in [('kernel','KERNEL'),('copy','MEMCPY'),('set','MEMSET'),('graph','GRAPH_TRACE'),('runtime','RUNTIME'),('driver','DRIVER')]:
        table='CUPTI_ACTIVITY_KIND_'+t
        if table not in tabs:continue
        d.row_factory=sqlite3.Row
        for r in d.execute('select * from '+table):
            r=dict(r);node=r.get('graphNodeId') or 0
            name=names[r['shortName']] if 'shortName' in r else names.get(r.get('nameId'),str(r.get('copyKind',t)))
            sym=r.get('demangledName');symbols[sym]=names.get(sym,'') if sym is not None else ''
            launch=[r.get(k,'') for k in ['bytes','gridX','gridY','gridZ','blockX','blockY','blockZ','registersPerThread','staticSharedMemory','dynamicSharedMemory']]
            records.append((typ,r['start'],r['end'],r['correlationId'],r.get('graphExecId') or r.get('graphId') or (node>>32),node,r.get('streamId',0),r.get('globalTid',0),name,sym,*launch))
    write(out/'nsys.csv.gz',['kind','start','end','corr','graph','node','stream','thread','name','symbol','bytes','gridX','gridY','gridZ','blockX','blockY','blockZ','registers','static_smem','dynamic_smem'],records)
    if symbols:write(out/'symbols.csv.gz',['id','demangled'],[(k,v) for k,v in symbols.items() if k is not None])
    for tab in ['CUPTI_ACTIVITY_KIND_SYNCHRONIZATION','CUPTI_ACTIVITY_KIND_CUDA_EVENT','CUDA_GRAPH_EVENTS','CUDA_GRAPH_NODE_EVENTS']:
        if tab in tabs:
            cur=d.execute('select * from '+tab);write(out/(tab.lower()+'.csv.gz'),[col[0] for col in cur.description],cur)
    if 'CUDA_GRAPH_NODE_EVENTS' in tabs:
        write(out/'clones.csv.gz',['node','original'],d.execute('select distinct graphNodeId,originalGraphNodeId from CUDA_GRAPH_NODE_EVENTS where originalGraphNodeId is not null'))
    if 'NVTX_EVENTS' in tabs:
        keep=[]
        for x in d.execute('select start,end,globalTid,text,textId from NVTX_EVENTS where end is not null'):
            tag=x[3] or names.get(x[4],'')
            if tag.startswith(('P2_','p2_replay_','Scheduler.','KVCacheManager.','GPUModelRunner.','CudaGraphManager.','OutputProcessor.','AsyncOutput.')):keep.append((x[0],x[1],x[2],tag))
        write(out/'ranges.csv.gz',['start','end','thread','name'],keep)
    d.close()
    (out/'nsys_source.json').write_text(json.dumps(dict(original_sha256=sha,records=len(records))))
if __name__=='__main__':
    for src in sorted(Path('local/nsys').glob('*.sqlite')):export(src)
