"""Trigger actual verification using natural code completion and repetitive generation; log accepted/rejected drafts."""
import hashlib,json,os,sys,time
from pathlib import Path
use_mp=os.environ.get('STALL_MP')=='1'
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='1' if use_mp else '0'
from vllm import LLM,SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
mode=sys.argv[1];block=int(sys.argv[2]);path='mpverify' if use_mp else 'verify';out=Path(f'results/{path}_{mode}_{block}');out.mkdir(exist_ok=False);checks=[]
fn=Scheduler.make_spec_decoding_stats
def watcher(self,stats,num_draft_tokens,num_accepted_tokens):
    if active:checks.append((int(num_draft_tokens),int(num_accepted_tokens)))
    return fn(self,stats,num_draft_tokens,num_accepted_tokens)
if not use_mp:Scheduler.make_spec_decoding_stats=watcher
active=False
extra={'speculative_config':{'method':'ngram','num_speculative_tokens':3,'prompt_lookup_max':4,'prompt_lookup_min':1}} if mode=='ngram' else {}
llm=LLM(model=os.environ['LLAMA'],dtype='bfloat16',max_model_len=2048,max_num_batched_tokens=2048,max_num_seqs=8,gpu_memory_utilization=.63,disable_log_stats=False,enable_prefix_caching=False,compilation_config={'cudagraph_capture_sizes':[1,2,4,8]},**extra)
engine=llm.llm_engine
if use_mp:
    real_output=engine.engine_core.get_output
    def get_output():
        o=real_output();st=getattr(o,'scheduler_stats',None);v=getattr(st,'spec_decoding_stats',None)
        if active and v:checks.append((int(v.num_draft_tokens),int(v.num_accepted_tokens)))
        return o
    engine.engine_core.get_output=get_output
texts={'code':"def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\ndef factorial(n):\n    ",
       'copy':('The rain in Spain stays mainly in the plain.\n'*12)+'The rain in Spain',
       'format':''.join(f'item_{i:02}: status=ready, priority=normal\n' for i in range(24))+'item_24:'}
def run(name,rep):
    global active
    checks.clear();active=True
    for j in range(4):engine.add_request(str(j),texts[name],SamplingParams(temperature=0,ignore_eos=True,max_tokens=96))
    steps=[];seen={};start=time.perf_counter_ns()
    while engine.has_unfinished_requests():
        a=time.perf_counter_ns();v=engine.step();ts=time.perf_counter_ns();steps.append([a,ts,[(x.request_id,len(x.outputs[0].token_ids)) for x in v]])
        for x in v:seen[x.request_id]=list(x.outputs[0].token_ids)
    assert all(len(v)==96 for v in seen.values()) and len(seen)==4
    active=False
    return dict(case=name,rep=rep,start=start,end=time.perf_counter_ns(),steps=steps,drafts=checks.copy(),outputs={j:hashlib.sha256(str(y).encode()).hexdigest()[:24] for j,y in seen.items()})
run('code',-1);data=[]
for rep in range(3):
    for name in texts:
        data.append(run(name,rep));(out/'verify.json').write_text(json.dumps(data,separators=(',',':')))
(out/'done.json').write_text(json.dumps(dict(mode=mode,block=block,client='multiprocess' if use_mp else 'inprocess')))
