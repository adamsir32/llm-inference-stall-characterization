"""Observe KV recovery on an isolated vLLM HTTP server under a live decode wave."""
import concurrent.futures as cf
import hashlib,json,os,random,re,signal,subprocess,sys,threading,time
from pathlib import Path
import requests
clock=time.perf_counter_ns
block=int(sys.argv[1]);sync=os.getenv('RESTORE_POLICY')=='sync'
label='sync_http_restore' if sync else 'http_restore'
out=Path(f'results/{label}_{block}');out.mkdir(exist_ok=False)
root='http://127.0.0.1:19379'
server_python=str(Path('local/vlatest/bin/python').absolute())
args=[server_python,'-m','vllm.entrypoints.openai.api_server','--host','127.0.0.1','--port','19379','--model',os.environ['LLAMA'],'--served-model-name','study','--dtype','bfloat16','--max-model-len','8704','--max-num-seqs','12','--max-num-batched-tokens','2048','--block-size','16','--kv-cache-memory-bytes',str(6*2**30),'--kv-offloading-size','1.75','--kv-offloading-backend','native','--compilation-config','{"cudagraph_capture_sizes":[1,2,4,8,12]}','--generation-config','vllm']
if sync:args+=['--no-async-scheduling']
log=open(f'local/{label}_{block}.log','w')
server=subprocess.Popen(args,start_new_session=True,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,VLLM_SERVER_DEV_MODE='1',VLLM_ENABLE_V1_MULTIPROCESSING='1'))
def send(prompt,n,gate=None):
    arr=clock();pub=[];ids=[]
    with requests.post(root+'/v1/completions',json=dict(model='study',prompt=prompt,max_tokens=n,temperature=0,ignore_eos=True,stream=True,return_token_ids=True),stream=True,timeout=60) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b'data: ') or line.endswith(b'[DONE]'):continue
            choices=json.loads(line[6:])['choices']
            for choice in choices:
                z=choice.get('token_ids') or []
                if z:ids.extend(z);pub.append([len(ids),clock()])
                if len(ids)>=4 and gate:gate.set()
    assert len(ids)==n,(n,pub)
    return dict(arrival=arr,pub=pub,sha=hashlib.sha256(str(ids).encode()).hexdigest()[:24])
def metrics():
    resp=requests.get(root+'/metrics',timeout=10);resp.raise_for_status()
    picked={}
    for line in resp.text.splitlines():
        if line.startswith('#') or not re.match(r'vllm:(kv_offload_load_bytes|external_prefix_cache_hits)(_total)?\{',line):continue
        k=line.split('{')[0];v=float(line.rsplit(' ',1)[1]);picked[k]=picked.get(k,0)+v
    return picked
try:
    for t in range(300):
        if server.poll() is not None:raise RuntimeError('server failed to start')
        try:
            if requests.get(root+'/v1/models',timeout=1).ok:break
        except requests.RequestException:pass
        time.sleep(1)
    else:raise RuntimeError('server readiness timeout')
    online=[[1400+j,553,681,721]*128 for j in range(8)]
    def online_prime():
        with cf.ThreadPoolExecutor(8) as p:list(p.map(lambda x:send(x,1),online))
    send([12],1);online_prime();rows=[]
    for rep in range(3):
        order=[(L,arm) for L in [1025,8193] for arm in ['restore','resident']]
        random.Random(543+block*11+rep).shuffle(order)
        for L,arm in order:
            donor=[2110]+[523,741,915,260]*((L-1)//4)
            send(donor,1);send([13],1)
            if arm=='restore':
                r=requests.post(root+'/reset_prefix_cache',params={'reset_external':'false'},timeout=30);r.raise_for_status()
            online_prime();m0=metrics();ready=threading.Event()
            with cf.ThreadPoolExecutor(9) as pool:
                bg=[pool.submit(send,p,24,ready if j==0 else None) for j,p in enumerate(online)]
                if not ready.wait(10):
                    for x in bg:x.result()
                    raise RuntimeError('decode trigger missed')
                fg=pool.submit(send,donor,8);val=fg.result();peers=[p.result() for p in bg]
            m1=metrics()
            rows.append(dict(block=block,rep=rep,L=L,arm=arm,donor=val,peers=peers,before=m0,after=m1))
            (out/'http_restore.json').write_text(json.dumps(rows,separators=(',',':')))
    (out/'done.json').write_text(json.dumps({'waves':len(rows),'host_offload_GiB':1.75}))
finally:
    if server.poll() is None:
        os.killpg(server.pid,signal.SIGTERM)
        try:server.wait(25)
        except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
    log.close()
