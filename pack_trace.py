"""Share lossless performance tables without exporting the profiler's host environment."""
from pathlib import Path
import sqlite3,sys,gzip,shutil,hashlib,json
src=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.parent.mkdir(exist_ok=True,parents=True)
if dest.exists():raise FileExistsError(dest)
tables=['StringIds','NVTX_EVENTS','CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET','CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER','GPU_METRICS','TARGET_INFO_GPU_METRICS']
with sqlite3.connect(dest) as db:
    db.execute('attach database ? as original',(str(src),))
    ids=set();counts={}
    for t in tables[1:]:
        q=db.execute('select sql from original.sqlite_master where type=? and name=?',('table',t)).fetchone()
        if not q:continue
        db.execute(q[0]);db.execute('insert into '+t+' select * from original.'+t)
        counts[t]=db.execute('select count(*) from '+t).fetchone()[0]
        cols={k[1] for k in db.execute('pragma table_info('+t+')')}
        for c in cols & {'shortName','demangledName','mangledName','nameId','textId'}:
            ids.update(i for i, in db.execute('select distinct '+c+' from '+t+' where '+c+' is not null'))
    db.execute('create table StringIds(id integer primary key,value text)')
    db.executemany('insert into StringIds select id,value from original.StringIds where id=?',((i,) for i in ids))
    db.execute('create index metric_time on GPU_METRICS(metricId,timestamp)')
with open(dest,'rb') as f,gzip.open(str(dest)+'.gz','wb',compresslevel=5) as g:shutil.copyfileobj(f,g)
print(src.name,'original_sha256',hashlib.file_digest(src.open('rb'),'sha256').hexdigest(),counts)
