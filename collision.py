"""Matched long-prefill arrival into a live decode. Fixed texts, tokens and arrival step."""
import hashlib,json,os,random,sys,time
from pathlib import Path
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
from vllm import LLM,SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
block,quota=map(int,sys.argv[1:3]);out=Path(f'results/collision_{block}_{quota}');out.mkdir(exist_ok=False)
clock=time.perf_counter_ns;steps=[];hook=Scheduler.schedule
def schedule(self,*args,**kwargs):
    v=hook(self,*args,**kwargs);steps.append(dict(v.num_scheduled_tokens));return v
Scheduler.schedule=schedule
l=LLM(model=os.environ['LLAMA'],dtype='bfloat16',max_model_len=4128,max_num_seqs=8,max_num_batched_tokens=quota,enable_prefix_caching=False,gpu_memory_utilization=.62,disable_log_stats=True,compilation_config={'cudagraph_capture_sizes':[1,2,4,8]})
e=l.llm_engine;t=l.get_tokenizer()
def prompt(text,n):
    x=t.encode(text,add_special_tokens=False);return {'prompt_token_ids':(x*((n+len(x)-1)//len(x)))[:n]}
def params(n):return SamplingParams(temperature=0,max_tokens=n,ignore_eos=True)
def run(arm,rep):
    live=prompt('Explain why demand paging causes faults in order. ',256);more=[prompt('Review '+str(j)+' and explain this state transition. ',4096) for j in range(2)]
    e.add_request('live',live,params(32));seen={};pub=[];arr={};step=0;submitted=False;s=clock();arr['live']=s;steps.clear()
    while e.has_unfinished_requests() or (arm!='solo' and not submitted):
        if not submitted and ((arm=='collide' and len(seen.get('live',[]))>=4) or (arm=='serial' and len(seen.get('live',[]))==32)):
            for j,p in enumerate(more):
                name='new'+str(j);arr[name]=clock();e.add_request(name,p,params(6))
            submitted=True
        z=e.step();stamp=clock()
        for item in z:
            tokens=list(item.outputs[0].token_ids)
            if len(tokens)>len(seen.get(item.request_id,[])):pub.append([step,item.request_id,len(tokens),stamp]);seen[item.request_id]=tokens
        step+=1
        assert step<200
    assert len(seen['live'])==32 and (arm=='solo' or all(len(seen[x])==6 for x in ('new0','new1')))
    return dict(rep=rep,arm=arm,start=s,end=clock(),arr=arr,pub=pub,rosters=steps.copy(),hashes={k:hashlib.sha256(str(x).encode()).hexdigest()[:24] for k,x in seen.items()})
run('collide',-1);rows=[]
for r in range(3):
    arms=['solo','serial','collide'];random.Random(501+block*7+r).shuffle(arms)
    for arm in arms:
        rows.append(run(arm,r));(out/'collision.json').write_text(json.dumps(rows,separators=(',',':')))
(out/'done.json').write_text(json.dumps(dict(block=block,quota=quota)))
