"""H100 engine exercise. A run owns one vLLM process. Plain timing, hooks and CUPTI are separate modes."""
import argparse,contextlib,hashlib,json,os,random,statistics,subprocess,sys,time
from pathlib import Path
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING','0')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('HF_HUB_OFFLINE','1')
from vllm import LLM,SamplingParams
from vllm.sampling_params import StructuredOutputsParams
import torch
clock=time.perf_counter_ns
p=argparse.ArgumentParser()
for k in ['model','family','out']:p.add_argument('--'+k,required=True)
p.add_argument('--mode',choices=['graph','eager','spec','async'],default='graph')
p.add_argument('--block',type=int,default=0);p.add_argument('--probe',choices=['plain','trace','hooks'],default='plain')
p.add_argument('--cases',default='chat,burst,stagger,long,code,prefix_cold,prefix_hot,json,complex,grammar_control,feedback,agent,repeat')
p.add_argument('--reps',type=int,default=3)
a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
rows=[];events=[];tick=-1;tag='';phase=''
def mark(name):
    return torch.cuda.nvtx.range(name) if a.probe=='trace' else contextlib.nullcontext()
def schedstat():
    return list(map(int,Path('/proc/thread-self/schedstat').read_text().split()[:2]))
if a.probe=='hooks':
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    from vllm.v1.engine.output_processor import OutputProcessor
    def wrap(cls,name):
        fn=getattr(cls,name,None)
        if not fn:return
        def hook(self,*args,**kwargs):
            if not tag:return fn(self,*args,**kwargs)
            s=clock();v=fn(self,*args,**kwargs);e=clock()
            extra=None
            if name=='schedule':
                extra=dict(tokens=dict(v.num_scheduled_tokens),draft={str(k):len(t) for k,t in getattr(v,'scheduled_spec_decode_tokens',{}).items()},preempted=len(getattr(v,'preempted_req_ids',[]) or []))
            events.append([tag,tick,name,s,e,extra])
            return v
        setattr(cls,name,hook)
    for cls,names in [(Scheduler,['schedule','update_from_output','get_grammar_bitmask']),(KVCacheManager,['get_computed_blocks','allocate_slots','free']),(GPUModelRunner,['_prepare_inputs','execute_model','_sample']),(OutputProcessor,['process_outputs'])]:
        for name in names:wrap(cls,name)
options=dict(model=a.model,dtype='bfloat16',seed=601,max_model_len=4096 if a.family=='granite' else 4608,max_num_seqs=12,max_num_batched_tokens=1024,gpu_memory_utilization=.65,enforce_eager=a.mode=='eager',enable_prefix_caching=True,disable_log_stats=True,generation_config='vllm',compilation_config={'cudagraph_capture_sizes':[1,2,4,8,12]})
if a.mode=='spec':options['speculative_config']={'method':'ngram','num_speculative_tokens':3,'prompt_lookup_max':5,'prompt_lookup_min':2}
if a.mode=='async':options['async_scheduling']=True
llm=LLM(**options);engine=llm.llm_engine;tok=llm.get_tokenizer()
text='Explain why shielding a memory read with a lock matters in a threaded program. '
code='Review this Python function and describe its output.\ndef factors(n):\n    return [k for k in range(1,n+1) if n%k==0]\n'
target='red blue green yellow red blue green yellow '
def ids(s,n):
    z=tok.encode(s,add_special_tokens=False);return (z*((n+len(z)-1)//len(z)))[:n]
def digest(tokens):return hashlib.sha256(bytes(str(tokens),'ascii')).hexdigest()[:24]
def toolrun():
    return subprocess.check_output([sys.executable,'tool_task.py'],text=True).strip()
def wave(case,rep,silent=False,previous=''):
    global tick,tag
    b={'chat':1,'long':4,'agent':1,'feedback':1,'code':4}.get(case,8)
    length=(4000 if a.family=='granite' else 4096) if case=='long' else (1024 if case.startswith('prefix') else 256)
    outlen=32 if case in ('json','complex','grammar_control','repeat') else 16
    if case=='agent':outlen=12
    unique=tok.encode('Session '+str(rep)+' '+case,add_special_tokens=False)
    if case.startswith('prefix'):unique=tok.encode('Prefix repeat '+str(rep),add_special_tokens=False)
    source=target if case=='repeat' else code if case in ('code','agent') else text
    batch=[([*unique,*ids(source,length-len(unique)-2),400+j,500+j]) for j in range(b)]
    if previous:
        batch[0]=tok.encode(code+'\nPrevious review and unit test result:\n'+previous+'\nGive a verdict.',add_special_tokens=False)
    def params(j):
        d=dict(temperature=0,max_tokens=outlen,ignore_eos=True)
        if j==0 and case in ('json','complex'):
            if case=='json':schema={'type':'object','properties':{'value':{'type':'integer'}},'required':['value'],'additionalProperties':False}
            else:schema={'type':'object','properties':{'state':{'enum':['case_'+str(i) for i in range(192)]},'result':{'type':'array','items':{'type':'integer'}}},'required':['state','result'],'additionalProperties':False}
            d['structured_outputs']=StructuredOutputsParams(json=schema)
        return SamplingParams(**d)
    pp=[params(i) for i in range(b)]
    if case.startswith('prefix'):
        assert engine.reset_prefix_cache() is not False
        if case=='prefix_hot':
            engine.add_request('priming',{'prompt_token_ids':batch[0][:-16]},SamplingParams(temperature=0,max_tokens=1))
            while engine.has_unfinished_requests():engine.step()
    key=f'{case}-{rep}'+('-next' if previous else '')
    tag='' if silent else key
    begin=clock();first={};last={};tokens={};arr={};pub=[];steps=[];tick=0
    with mark('wave/'+key):
        while len(last)<b or engine.has_unfinished_requests():
            take=list(range(b)) if tick==0 and case!='stagger' else ([tick//2] if case=='stagger' and tick%2==0 and tick//2<b else [])
            for j in take:
                arr[j]=clock()
                with mark('admit/'+key):engine.add_request(str(j),{'prompt_token_ids':batch[j]},pp[j])
            s=clock()
            if a.probe=='hooks':cpu=schedstat()
            with mark('step/'+key+'/'+str(tick)):ans=engine.step()
            e=clock();delta=None
            if a.probe=='hooks':delta=[v-u for u,v in zip(cpu,schedstat())]
            steps.append([tick,s,e,delta])
            for z in ans:
                j=int(z.request_id);v=z.outputs[0].token_ids
                if len(v)>len(tokens.get(j,[])):
                    pub.append([j,tick,e,len(v)]);first.setdefault(j,e);last[j]=e;tokens[j]=list(v)
            tick+=1
            if tick>10000:raise RuntimeError('engine failed to progress')
    end=clock();tag=''
    assert all(len(v)==outlen for v in tokens.values()) and len(tokens)==b,(case,[(j,len(v)) for j,v in tokens.items()])
    if not silent:
        rows.append(dict(case=case,rep=rep,key=key,B=b,context=[len(z) for z in batch],begin=begin,end=end,arr=arr,first=first,last=last,pub=pub,steps=steps,hashes={j:digest(v) for j,v in tokens.items()},tokens={j:len(v) for j,v in tokens.items()}))
    return tok.decode(tokens[0])
def save():
    (out/'waves.json').write_text(json.dumps(rows,separators=(',',':')))
    if events:(out/'events.json').write_text(json.dumps(events,separators=(',',':')))
wave('chat',-1,True);wave('burst',-1,True)
cases=a.cases.split(',')
if a.probe=='trace':torch.cuda.cudart().cudaProfilerStart()
for rep in range(a.reps):
    seq=cases.copy();random.Random(177+a.block*97+rep).shuffle(seq)
    for case in seq:
        print('RUN',rep,case,flush=True)
        response=wave(case,rep)
        if case in ('agent','feedback'):
            t=clock()
            with mark('tool/'+case+'-'+str(rep)):
                summary=toolrun() if case=='agent' else 'Review complete.'
            u=clock()
            rows[-1]['tool_ns']=[t,u];rows[-1]['tool_result']=summary
            wave(case,rep,previous=response+' '+summary)
        save()
if a.probe=='trace':torch.cuda.cudart().cudaProfilerStop()
(out/'done.json').write_text(json.dumps(dict(model=a.family,engine='vllm',mode=a.mode,block=a.block,probe=a.probe,reps=a.reps,cases=cases)))
