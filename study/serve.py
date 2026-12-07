"""Warm mature vLLM, measure independent cold/hot prefix pairs and an AST-search Agent."""
import argparse,csv,ctypes,hashlib,json,os,random,subprocess,sys,time
from pathlib import Path
import torch
from vllm import LLM,SamplingParams
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

p=argparse.ArgumentParser()
p.add_argument('model');p.add_argument('kind',choices=['time','trace','eager','cap','routes','ncu','eagercheck','pages','tile32','tile128','range','alias','aliast','aliasrange','scanattn','scantrace'])
p.add_argument('block',type=int);p.add_argument('--focus',default='decode')
a=p.parse_args()
dest=Path(os.environ['OUT']);dest.mkdir(exist_ok=True,parents=True)
clock=time.perf_counter_ns
def write(name,rows):
    if rows:
        with (dest/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
model=os.environ['GRANITE' if a.model=='granite' else 'LLAMA']
config=json.loads((Path(model)/'config.json').read_text())
(dest/'model.json').write_text(json.dumps({k:config.get(k) for k in ['model_type','hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','num_key_value_heads','head_dim','num_local_experts','num_experts_per_tok','vocab_size','tie_word_embeddings']}))
opts=dict(model=model,dtype='bfloat16',max_model_len=4096,max_num_seqs=32,max_num_batched_tokens=4096,kv_cache_memory_bytes=7*2**30,enable_prefix_caching=True,disable_log_stats=True,compilation_config={'cudagraph_capture_sizes':[1,2,4,8,16,32]})
if a.kind in ('scanattn','scantrace'):
    import attention_control
    attention_arm=os.environ['WORK_ATTN_ARM']
    observed_wrappers=attention_control.configure(attention_arm,opts)
if a.model=='fp8':opts['quantization']='fp8'
if a.kind in ('eager','routes','ncu','eagercheck'):opts['enforce_eager']=True
hook=None
if a.kind in ('routes','cap','tile32','tile128'):
    import moe
    hook=moe.install(dest,a.kind,config,a.block)
LL=LLM(**opts);engine=LL.llm_engine;tok=LL.get_tokenizer()
nc=a.kind in ('ncu','range','aliasrange'); traced=a.kind in ('trace','scantrace')
if traced:collector=ctypes.CDLL(str(Path('local/collector13.so').resolve()))
requests=[];waves=[];steps=[];tools=[];calls=[];active=None;phase='';current_step=0
original=GPUModelRunner.execute_model
def execute(self,scheduler_output,*args,**kwargs):
    if active is None:return original(self,scheduler_output,*args,**kwargs)
    ns=dict(scheduler_output.num_scheduled_tokens)
    stage='prefill' if any(n>1 for n in ns.values()) else 'single-token'
    if hook:hook.set_context(active['work'],stage,current_step,ns)
    select=nc and ((active['work']=='independent' and ((a.focus=='prefill' and current_step==0) or (a.focus=='decode' and current_step==5))) or (active['work']=='agent_summary' and current_step==0 and a.focus=='agent'))
    select=select or (a.kind=='aliasrange' and active['work']=='alias_'+a.focus and current_step==5)
    if select and a.kind in ('range','aliasrange'):
        torch.cuda.synchronize()
        (dest/'selected.json').write_text(json.dumps(dict(**active,step=current_step,counts=ns,phase=a.focus)))
    handles=[]
    region=os.environ.get('PROFILE_REGION','model')
    if select and region!='model':
        matches=[(name,m) for name,m in self.get_model().named_modules() if name.endswith('layers.0.'+region)]
        assert len(matches)==1,(region,[x for x,m in self.get_model().named_modules() if x.endswith('qkv_proj')][:2])
        name,module=matches[0]
        def start(m,ins):
            shape=list(ins[0].shape);w=getattr(m,'weight',None)
            evidence=dict(module=name,input_shape=shape,input_dtype=str(ins[0].dtype),weight_shape=list(w.shape) if w is not None else None,weight_dtype=str(w.dtype) if w is not None else None,request_counts=ns,focus=a.focus,out_features=getattr(m,'output_size_per_partition',None))
            (dest/'operand.json').write_text(json.dumps(evidence))
            torch.cuda.cudart().cudaProfilerStart()
        def stop(m,ins,res):torch.cuda.cudart().cudaProfilerStop()
        handles=[module.register_forward_pre_hook(start),module.register_forward_hook(stop)]
    elif select:torch.cuda.cudart().cudaProfilerStart()
    t=clock()
    result=original(self,scheduler_output,*args,**kwargs)
    end=clock()
    for h in handles:h.remove()
    if select and not handles:
        if a.kind in ('range','aliasrange'):torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    calls.append(dict(**active,step=current_step,stage=stage,begin=t,end=end,counts=json.dumps(ns,separators=(',',':'))))
    return result
GPUModelRunner.execute_model=execute
pages=[]
if a.kind in ('pages','aliast'):
    from vllm.v1.core.sched.scheduler import Scheduler
    native_schedule=Scheduler.schedule
    def schedule(self,*args,**kw):
        res=native_schedule(self,*args,**kw)
        if active is not None and current_step in (0,1,5):
            for key,num in res.num_scheduled_tokens.items():
                group=self.kv_cache_manager.get_block_ids(key)
                pages.append(dict(**active,step=current_step,rid=key,num=num,block_ids=json.dumps(group)))
        return res
    Scheduler.schedule=schedule
def params(n):return SamplingParams(temperature=0,max_tokens=n,ignore_eos=True,detokenize=False)
def run(tag,inputs,n,rep,salt,measure=True):
    global active,current_step
    unique=f'{tag}-{rep}-{len(waves)}';ids={};cached={};pub={};labs=[]
    t0=clock()
    for i,ids_in in enumerate(inputs):
        label=unique+'-'+str(i);labs.append(label)
        engine.add_request(label,{'prompt_token_ids':ids_in,'cache_salt':salt[i] if isinstance(salt,list) else salt},params(n))
    row=dict(work=tag,rep=rep,B=len(inputs),L=len(inputs[0]),tokens=n)
    current_step=0;active=row if measure and (traced or nc or a.kind in ('routes','pages','aliast')) else None
    while engine.has_unfinished_requests():
        start=clock();outputs=engine.step();end=clock()
        if measure:steps.append(dict(**row,step=current_step,begin=start,end=end))
        for x in outputs:
            r=x.request_id;v=list(x.outputs[0].token_ids)
            if v and len(v)>len(ids.get(r,())):pub.setdefault(r,[]).append((len(v),end));ids[r]=v
            if x.num_cached_tokens is not None:cached[r]=int(x.num_cached_tokens)
        current_step+=1
    active=None
    t1=clock()
    assert len(ids)==len(inputs) and all(len(v)==n for v in ids.values())
    if measure:
        waves.append(dict(**row,begin=t0,end=t1))
        for rid,ins in zip(labs,inputs):
            requests.append(dict(**row,rid=rid,index=labs.index(rid),input_sha=digest(ins),output_sha=digest(ids[rid]),cached=cached.get(rid),first=pub[rid][0][1],last=pub[rid][-1][1]))
    return [ids[r] for r in labs]
def data(B,L,prefix):
    common=random.Random(811+L).choices(range(100,12000),k=prefix)
    return [common+random.Random(3701+L+17*i).choices(range(100,12000),k=L-prefix) for i in range(B)]
def begin():
    if traced:torch.cuda.synchronize();collector.begin(os.fsencode(str(dest)))
def finish():
    if traced:torch.cuda.synchronize();collector.finish()
def put():
    for label,rs in [('requests',requests),('waves',waves),('steps',steps),('tools',tools),('calls',calls)]:write(label,rs)
run('warm',data(8,512,0),8,-1,'warmup',False)
if hook:hook.ready()
begin()
if a.kind in ('routes','ncu','eagercheck','eager','cap','tile32','tile128','range'):
    cases=[(8,1024)] if nc else [(1,1024),(8,1024),(16,1024),(32,1024)]
else:
    cases=[(8,1024)] if traced else [(1,1024),(8,1024),(16,1024),(32,1024),(4,3072)]
if a.kind=='scanattn':cases=[(1,1024),(8,1024),(8,3072),(16,1024)]
if a.kind.startswith('alias'):cases=[]
for B,L in cases:
    for rep in range(1 if traced or nc or a.kind=='routes' else 2):
        run('independent',data(B,L,0),12 if traced or nc or a.kind=='routes' else 48,rep,f'ind-{B}-{L}-{rep}')
if a.kind in ('time','trace','pages'):
    for L,prefix in ([(1024,768)] if traced else [(1024,256),(1024,768),(3072,2816)]):
        B=8; matrix=data(B,L,prefix)
        pairs=['hot','cold'];random.Random(71+a.block+prefix).shuffle(pairs)
        for arm in pairs:
            base=f'share-{L}-{prefix}-{arm}';run('prime', [matrix[0][:prefix]],1,-1,base,False)
            run('prefix_'+arm+'_'+str(prefix),matrix,12 if traced else 48,0,base if arm=='hot' else base+'-private')
if a.kind in ('time','trace','pages','cap','tile32','tile128','scanattn') or a.focus=='agent':
    lib=Path('study/tool.py').read_text()
    review=tok.encode('Inspect this Python code. Name a function to inspect and explain your choice.\n'+lib,add_special_tokens=False)
    for rep in range(1 if traced or nc else 3):
        w0=clock();result=run('agent_review',[review],16,rep,'agent-review-'+str(rep));k0=clock()
        text=tok.decode(result[0]);proc=subprocess.run([sys.executable,'-I','-S','study/tool.py'],input=text,text=True,capture_output=True,check=True)
        payload=json.loads(proc.stdout);k1=clock()
        prompt=tok.encode('Code under review:\n'+lib+'\nReview:\n'+text+'\nAST search result:\n'+proc.stdout+'\nSummarize which functions were found.',add_special_tokens=False)
        run('agent_summary',[prompt],16,rep,'agent-summary-'+str(rep))
        tools.append(dict(rep=rep,start=w0,tool_begin=k0,tool_end=k1,end=clock(),hits=len(payload['matched']),indexed=len(payload['functions']),query_sha=digest(text),tool_sha=digest(payload)))
if a.kind.startswith('alias'):
    cases=[(8,3072,2816)] if a.kind=='aliasrange' else [(8,1024,768),(8,3072,2816),(16,3072,2816)]
    for B,L,prefix in cases:
        inputs=data(B,L,prefix);order=['private','shared'];random.Random(95+a.block+B+L).shuffle(order)
        if a.kind=='aliasrange':order=[a.focus]
        for rep in range(1 if a.kind!='alias' else 3):
            for tag in (order if rep%2==0 else order[::-1]):
                common=f'alias-{B}-{L}-{tag}-{rep}'
                salts=[common if tag=='shared' else common+'-'+str(i) for i in range(B)]
                for i in range(B):run('prime',[inputs[i][:prefix]],1,-1,salts[i],False)
                run('alias_'+tag,inputs,16 if a.kind=='aliasrange' else 64,rep,salts)
finish()
write('pages',pages)
if a.kind in ('pages','aliast'):
    (dest/'page_config.json').write_text(json.dumps(dict(block_size=engine.vllm_config.cache_config.block_size,cache_dtype=str(engine.vllm_config.cache_config.cache_dtype))))
if hook:hook.finish()
put()
if a.kind in ('scanattn','scantrace'):attention_control.save(dest,attention_arm,observed_wrappers)
(dest/'done.json').write_text(json.dumps(dict(model=a.model,kind=a.kind,block=a.block,steps=len(steps),async_scheduling=engine.vllm_config.scheduler_config.async_scheduling,graph=str(engine.vllm_config.compilation_config.cudagraph_mode),torch=torch.__version__)))
