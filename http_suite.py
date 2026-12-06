"""Matched streaming-client experiments on real local OpenAI-compatible servers."""
import argparse,concurrent.futures as cf,hashlib,json,os,random,signal,socket,subprocess,sys,time
from pathlib import Path
import requests
p=argparse.ArgumentParser()
for k in ['framework','model','family','python','out']:p.add_argument('--'+k,required=True)
p.add_argument('--block',type=int,default=0);p.add_argument('--port',type=int,default=19371);p.add_argument('--reps',type=int,default=3)
p.add_argument('--study',choices=['standard','cold','profile'],default='standard')
p.add_argument('--startup-timeout',type=int,default=360)
a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False);clock=time.perf_counter_ns
allowed=sorted(os.sched_getaffinity(0));cpus=([8,9,10,11,12,13,14,15] if set(range(8,16))<=set(allowed) else allowed[:8]);infer=cpus[:4];other=cpus[4:]
prefix=['taskset','-c',','.join(map(str,infer)),a.python,'-m']
if a.framework.startswith('sg'):
    cmd=prefix+['sglang.launch_server','--model-path',a.model,'--host','127.0.0.1','--port',str(a.port),'--served-model-name','study','--dtype','bfloat16','--attention-backend','triton','--sampling-backend','pytorch','--mem-fraction-static','0.66','--context-length','4096','--cuda-graph-max-bs','8','--disable-custom-all-reduce']
else:
    cmd=prefix+['vllm.entrypoints.openai.api_server','--model',a.model,'--host','127.0.0.1','--port',str(a.port),'--served-model-name','study','--dtype','bfloat16','--max-model-len','4096','--max-num-seqs','12','--max-num-batched-tokens','1024','--gpu-memory-utilization','.66','--generation-config','vllm']

if a.framework=='latest':cmd+=['--compilation-config','{"cudagraph_capture_sizes":[1,2,4,8,12]}']
if a.framework=='sglatest':
    cmd[cmd.index('--cuda-graph-max-bs')]='--cuda-graph-max-bs-decode'
    for flag in ['--attention-backend','--sampling-backend']:
        i=cmd.index(flag);del cmd[i:i+2]
profdir=(Path('local')/('kineto_'+out.name)).resolve()
admin_headers={}
if a.study=='profile' and a.framework.startswith('sg'):
    import secrets
    key='profile_'+secrets.token_urlsafe(24)
    cmd+=['--admin-api-key',key]
    admin_headers={'Authorization':'Bearer '+key}
if a.study=='profile' and a.framework=='latest':
    cmd+=['--profiler-config',json.dumps({'profiler':'torch','torch_profiler_dir':str(profdir),'torch_profiler_with_stack':False})]
root=f'http://127.0.0.1:{a.port}'
os.environ['PATH']=str(Path(a.python).resolve().parent)+os.pathsep+str(Path(a.python).absolute().parent)+os.pathsep+os.environ['PATH']
log=open(Path('local')/(out.name+'.server.log'),'w')
server=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
rows=[]
def request(j,case,rep,start):
    payload=dict(model='study',prompt='Review this implementation. def square(x): return x*x. Explain its behavior. '+str(j)+' '+str(rep),
                 max_tokens=24,temperature=0,stream=True,stream_options={'include_usage':True},ignore_eos=True)
    if case=='grammar' and j==0:
        if a.framework.startswith('sg'):payload['regex']='(ok|pass|retry|fail)( [a-z]+)*'
        else:payload['structured_outputs']={'regex':'(ok|pass|retry|fail)( [a-z]+)*'}
    if case in ('cold_schema','warm_schema','prime_schema') and j==0:
        choices=['state_'+str(rep)+'_'+format(i,'03d') for i in range(192)]
        schema={'type':'object','properties':{'state':{'enum':choices},'values':{'type':'array','items':{'type':'integer'}}},'required':['state','values'],'additionalProperties':False}
        if a.framework.startswith('sg'):payload['json_schema']=json.dumps(schema)
        else:payload['structured_outputs']={'json':schema}
    if case=='steady':
        due=start+2_000_000*j
        while clock()<due:time.sleep(max(0,(due-clock())/1e9))
    t=clock();pub=[];chunks=[];count=None
    with requests.post(root+'/v1/completions',json=payload,stream=True,timeout=90) as r:
        if r.status_code!=200:raise RuntimeError(str(r.status_code)+' '+r.text[:350])
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b'data: ') or line.endswith(b'[DONE]'):continue
            d=json.loads(line[6:]);u=d.get('usage')
            if u:count=u['completion_tokens']
            for z in d.get('choices',[]):
                if z.get('text'):
                    pub.append(clock());chunks.append(z['text'])
    assert count==24 and pub,(case,count,len(pub))
    text=''.join(chunks)
    if case=='grammar' and j==0:
        assert text.startswith(('ok','pass','retry','fail')),text
    if j==0 and case in ('cold_schema','warm_schema'):assert text.lstrip().startswith('{'),text
    return dict(j=j,arrival=t,first=pub[0],last=pub[-1],finish=clock(),pub=pub,count=count,hash=hashlib.sha256(text.encode()).hexdigest()[:24])
def wave(case,rep):
    jobs=[]
    if case.startswith('tools'):
        cores=infer if case=='tools_shared' else other
        for j in range(6):
            jobs.append(subprocess.Popen(['taskset','-c',','.join(map(str,cores)),sys.executable,'compile_tool.py'],stdout=subprocess.PIPE))
    s=clock();b=1 if case=='solo' else 8
    with cf.ThreadPoolExecutor(b) as pool:
        rr=list(pool.map(lambda j:request(j,case,rep,s),range(b)))
    e=clock();answers=[j.communicate()[0].decode().strip() for j in jobs]
    assert all(j.returncode==0 for j in jobs) and len(set(answers))<=1
    return dict(case=case,rep=rep,start=s,text_end=e,join=clock(),requests=rr,tool_digests=answers)
try:
    for i in range(a.startup_timeout):
        if server.poll() is not None:raise RuntimeError('server exited: '+str(server.returncode))
        try:
            if requests.get(root+'/v1/models',timeout=1).ok:break
        except requests.RequestException:pass
        time.sleep(1)
    else:raise RuntimeError('server startup exceeded six minutes')
    wave('burst',-1);wave('grammar',-1)
    if a.study=='profile':
        profdir.mkdir(exist_ok=True)
        def snapshot():
            a=clock();t=time.time_ns();b=clock();return [(a+b)//2,t,b-a]
        anchors=[snapshot()]
        kw={'json':{'output_dir':str(profdir),'activities':['CPU','GPU']}} if a.framework.startswith('sg') else {}
        resp=requests.post(root+'/start_profile',timeout=60,headers=admin_headers,**kw);resp.raise_for_status()
        rows.append(wave('burst',0))
        resp=requests.post(root+'/stop_profile',timeout=180,headers=admin_headers);resp.raise_for_status()
        anchors.append(snapshot());(out/'anchors.json').write_text(json.dumps(anchors))
        (out/'http.json').write_text(json.dumps(rows,separators=(',',':')))
    for rep in range(0 if a.study=='profile' else a.reps):
        if a.study=='cold':
            wave('burst',rep)
            order=['cold_schema','warm_schema','burst']
        else:
            order=['solo','burst','steady','grammar','tools_shared','tools_disjoint']
            random.Random(99+a.block*101+rep).shuffle(order)
        for case in order:
            print('RUN',rep,case,flush=True);rows.append(wave(case,rep))
            (out/'http.json').write_text(json.dumps(rows,separators=(',',':')))
    (out/'done.json').write_text(json.dumps(dict(family=a.family,framework=a.framework,block=a.block,inference_cores=infer,disjoint_cores=other)))
finally:
    if server.poll() is None:
        os.killpg(server.pid,signal.SIGTERM)
        try:server.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid,signal.SIGKILL);server.wait()
    log.close()
