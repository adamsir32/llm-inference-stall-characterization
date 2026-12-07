"""Streaming HTTP waves with the same input token IDs and output budgets as the direct engine."""
import concurrent.futures as cf,csv,hashlib,json,os,random,signal,socket,subprocess,sys,threading,time
from pathlib import Path
import requests
fw,family,block=sys.argv[1:4];block=int(block);model=os.environ[family.upper()];out=Path(f'phase2/raw/http_{fw}_{family}_{block}')
out.mkdir(parents=True,exist_ok=True);clock=time.perf_counter_ns
with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
url=f'http://127.0.0.1:{port}';usual=['--host','127.0.0.1','--port',str(port),'--served-model-name','study']
if fw=='vllm':
    cmd=[os.environ['VP'],'-m','vllm.entrypoints.openai.api_server','--model',model,'--dtype','bfloat16','--max-model-len','4096','--max-num-seqs','32','--max-num-batched-tokens','4096','--kv-cache-memory-bytes',str(8*2**30),'--no-enable-prefix-caching','--compilation-config','{"cudagraph_capture_sizes":[1,4,8,16,32]}']+usual
else:
    cmd=[os.environ['SP'],'-m','sglang.launch_server','--model-path',model,'--dtype','bfloat16','--mem-fraction-static','.57','--context-length','4096','--cuda-graph-max-bs-decode','32','--disable-radix-cache','--disable-custom-all-reduce']+usual
env=dict(os.environ,VLLM_ENABLE_V1_MULTIPROCESSING='1')
env['PATH']=str(Path(cmd[0]).parent)+':'+env['PATH']
f=open('local/'+out.name+'.log','w');proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
def one(rid,ids,n,bar):
    args=dict(model='study',prompt=ids,max_tokens=n,temperature=0,stream=True,stream_options={'include_usage':True},ignore_eos=True)
    if fw=='vllm':args['return_token_ids']=True
    bar.wait();start=clock();text='';tokens=[];ts=[];count=None
    with requests.post(url+'/v1/completions',json=args,stream=True,timeout=180) as r:
        if r.status_code!=200:raise RuntimeError(str(r.status_code)+r.text[:300])
        for ln in r.iter_lines(chunk_size=1):
            if not ln.startswith(b'data: ') or ln==b'data: [DONE]':continue
            ev=json.loads(ln[6:]);t=clock()
            if ev.get('usage'):count=ev['usage']['completion_tokens']
            if ev.get('choices'):
                c=ev['choices'][0];ids=c.get('token_ids') or [];s=c.get('text','');text+=s;tokens.extend(ids)
                if s or ids:ts.append(t)
    assert count==n and ts,(count,n)
    return dict(rid=rid,start=start,first=ts[0],last=ts[-1],end=clock(),count=count,text_sha=hashlib.sha256(text.encode()).hexdigest(),id_sha=hashlib.sha256(str(tokens).encode()).hexdigest() if len(tokens)==n else '',chunks=json.dumps(ts))
try:
    for i in range(500):
        if proc.poll() is not None:raise RuntimeError('server exited:'+str(proc.returncode))
        try:
            if requests.get(url+'/v1/models',timeout=1).ok:break
        except requests.RequestException:pass
        time.sleep(1)
    else:raise TimeoutError('server startup')
    rows=[]
    for b in [1,8,32]:
        rng=random.Random(791+b+1024);ps=[[rng.randrange(80,3000) for _ in range(1024)] for i in range(b)]
        for rep,n in [(-1,8),(0,128),(1,128)]:
            bar=threading.Barrier(b)
            with cf.ThreadPoolExecutor(b) as pool:result=list(pool.map(lambda i:one(i,ps[i],n,bar),range(b)))
            if rep>=0:
                rows.extend(dict(B=b,L=1024,rep=rep,**v) for v in result)
                with (out/'http.csv').open('w',newline='') as fd:w=csv.DictWriter(fd,list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'done.json').write_text(json.dumps({'requests':len(rows)}))
finally:
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(35)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    f.close()
