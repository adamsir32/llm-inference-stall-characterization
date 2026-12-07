"""Join device activity to actual worker submissions, with causal-token and exclusive-time accounting."""
from common import *
from bisect import bisect_right

def family(name):
    n=name.lower()
    if n.startswith(('triton_red_fused','triton_poi_fused','triton_per_fused')) and 'amax' in n and 'scaled_mm' in n:return 'quantize/scale'
    if 'fused_moe_kernel' in n:return 'expert GEMM'
    if any(t in n for t in ('moe_sum','topkgating','topksoftmax')):return 'router/combine'
    if any(t in n for t in ('moe_align','expert_tokens','sort_expert','permute','moe_permute')):return 'route/align'
    if 'reshape_and_cache' in n or 'concat_and_cache' in n:return 'KV write'
    if ('combine' in n and ('flash' in n or 'attn' in n)) or ('flashinfer' in n and 'mergestate' in n):return 'attention reduction'
    if 'flashinfer' in n and ('prefillwithkvcache' in n or 'decodewithpagedkvcache' in n):return 'attention'
    if any(x in n for x in ['flashattn','flash_fwd','fmha','batchdecode','batchprefill','pagedattention']):return 'attention'
    if any(x in n for x in ['nvjet','gemm','gemv','matmul','scaled_mm','xmma','cutlass_3']):return 'dense GEMM'
    if any(x in n for x in ['quant','scaledfp8','cast_to_fp8','absmax']):return 'quantize/scale'
    if any(x in n for x in ['rms_norm','rmsnorm','layernorm']):return 'norm/fused norm'
    if any(x in n for x in ['silu','act_and_mul','gelu']):return 'activation'
    if any(x in n for x in ['rotary','rope','index_select','embedding','gather']):return 'embedding/rope/index'
    if any(x in n for x in ['sample','softmax','topk','argmax','gumbel']):return 'sample/select'
    if any(x in n for x in ['copy','fill','memset']):return 'copy/fill kernel'
    if any(x in n for x in ['elementwise','triton_poi','triton_per','vectorized']):return 'other elementwise'
    return 'unclassified kernel'

def containing(t,spans,starts):
    i=bisect_right(starts,t)-1
    return spans[i] if i>=0 and t<int(spans[i]['end']) else None

def workload(p,model,b):
    cfg=data(p/'model.json');h=cfg['hidden_size'];mid=cfg['intermediate_size'];q=cfg['num_attention_heads'];v=cfg['num_key_value_heads'];layers=cfg['num_hidden_layers'];d=cfg['head_dim'] or h//q
    e=cfg['num_local_experts'] or 0;top=cfg['num_experts_per_tok'] or 1
    reqs={r['rid']:r for r in read(p/'requests.csv')};cursor={};calls=read(p/'calls.csv')
    flop=[];checks=[]
    for c in calls:
        counts=json.loads(c['counts']);pairs=0;kv_req=0;prompt=decode=preds=0
        for k,n in counts.items():
            rid=k if k in reqs else k.rsplit('-',1)[0];r=reqs[rid];L=int(r['L'])
            before=cursor.get(rid,int(r['cached'] or 0));t=before+n;prefix=min(n,max(0,L-before))
            prompt+=prefix;decode+=n-prefix;preds+=max(0,t-max(before,L-1))
            pairs+=n*before+n*(n+1)//2;kv_req+=t
            cursor[rid]=t
        t=sum(counts.values());stage='mixed' if prompt and decode else ('prefill' if prompt else ('decode' if decode else 'empty'))
        c['phase']=stage
        key=dict(model=model,block=b,work=c['work'],step=int(c['step']),phase=stage,request_B=c['B'],prompt_L=c['L'],requests=len(counts),scheduled=t,prompt_rows=prompt,decode_rows=decode)
        linear_bytes=1 if model=='fp8' else 2
        ops=[('QKV',2*t*h*(q+2*v)*d*layers,linear_bytes*h*(q+2*v)*d*layers if t else 0),('O',2*t*h*q*d*layers,linear_bytes*h*q*d*layers if t else 0),('attention QK/PV',4*pairs*q*d*layers,None),('KV write',0,None),('gate/up/down',6*t*h*mid*top*layers,3*h*mid*linear_bytes*layers if t and not e else None),('router logits',2*t*h*e*layers,2*h*e*layers if t else 0),('LM head',2*preds*h*cfg['vocab_size'],None)]
        for op,f,w in ops:
            flop.append(dict(key,operator=op,useful_dot_flop=f,distinct_weight_bytes_per_step=w,kv_request_bytes_once=(kv_req*2*v*d*2*layers if op=='attention QK/PV' else None),kv_logical_write_bytes=(t*2*v*d*2*layers if op=='KV write' else None),causal_pairs=pairs if op=='attention QK/PV' else None,logit_rows=preds if op=='LM head' else None))
    for rid,r in reqs.items():
        expect=int(r['L'])+int(r['tokens'])-1;used=cursor.get(rid,0)
        checks.append(dict(model=model,block=b,work=r['work'],rid=rid,cached=r['cached'],expected_final_position=expect,observed_final_position=used,extra=used-expect))
    return flop,checks,calls

def trace(p,model,b,calls):
    anchors=read(p/'anchors.csv');best=min(anchors,key=lambda r:int(r['hi'])-int(r['lo']));offset=(int(best['hi'])+int(best['lo']))//2-int(best['cupti'])
    cs=sorted(calls,key=lambda r:int(r['begin']));starts=[int(r['begin']) for r in cs]
    path=p/'activities.csv.gz';events=read(path if path.exists() else p/'activities.csv')
    match={};wave=read(p/'waves.csv')
    for r in events:
        r['a']=int(r['start'])+offset;r['z']=int(r['end'])+offset
        if r['kind'] in ('driver','runtime'):
            c=containing(r['a'],cs,starts)
            if c is not None:match[r['corr']]=c
    dev=[r for r in events if r['kind'] in ('kernel','copy','set') and r['z']>r['a']]
    inventory=[];part=[];bykernel=defaultdict(lambda:[0,0])
    for w in wave:
        lo=int(w['begin']);hi=int(w['end']);edges=[(lo,0,''),(hi,0,'')];marks=Counter()
        for r in dev:
            a,z=max(lo,r['a']),min(hi,r['z'])
            if z<=a:continue
            fn=family(r['name']) if r['kind']=='kernel' else ({'1':'H2D','2':'D2H','8':'D2D'}.get(r['name'],'other copy') if r['kind']=='copy' else 'memset')
            owner=match.get(r['corr']);phase=owner['phase'] if owner and owner['work']==w['work'] else 'outside runner/unknown'
            key=(phase,fn,r['kind'],r['name'])
            bykernel[w['work'],*key][0]+=1;bykernel[w['work'],*key][1]+=z-a
            edges.extend([(a,1,(phase,fn)),(z,-1,(phase,fn))])
        total=Counter();cursor=lo
        for stamp,delta,key in sorted(edges,key=lambda x:x[0]):
            if stamp>cursor:
                live=[k for k,v in marks.items() if v]
                label=live[0] if len(live)==1 else (('multiple','overlap') if live else ('outside devices','no observed activity'))
                total[label]+=stamp-cursor;cursor=stamp
            if delta:marks[key]+=delta
        assert sum(total.values())==hi-lo
        for (phase,fn),v in sorted(total.items()):
            part.append(dict(model=model,block=b,work=w['work'],B=w['B'],L=w['L'],phase=phase,family=fn,ns=v,wave_ns=hi-lo,share=100*v/(hi-lo)))
    for (work,stage,fn,kind,name),(n,v) in bykernel.items():
        inventory.append(dict(model=model,block=b,work=work,phase=stage,family=fn,kind=kind,symbol=name,count=n,device_sum_ns=v))
    return part,inventory

def main():
    fl=[];ck=[];pt=[];inv=[]
    for p in complete('*_trace_*'):
        meta=data(p/'done.json');model=meta['model'];b=meta['block']
        f,c,cs=workload(p,model,b);fl+=f;ck+=c
        t,k=trace(p,model,b,cs);pt+=t;inv+=k
    write('useful_work_by_call.csv.gz',fl);write('token_account.csv',ck);write('time_partitions.csv',pt);write('kernel_inventory.csv.gz',inv)
    footprint=[]
    for key,rows in group(fl,['model','block','work','phase','operator']).items():
        z=dict(zip(['model','block','work','phase','operator'],key))
        for k in ['useful_dot_flop','distinct_weight_bytes_per_step','kv_request_bytes_once','kv_logical_write_bytes','causal_pairs','logit_rows']:
            vs=[r[k] for r in rows if r[k] is not None];z[k]=sum(vs) if vs else None
        footprint.append(z)
    write('operator_work.csv',footprint)
if __name__=='__main__':main()
