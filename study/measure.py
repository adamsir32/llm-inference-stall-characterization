"""Pair whole-request results and record route counts, physical sharing and causal controls."""
from common import *

def timing():
    waves=[];pairs=[];agents=[];jobs={}
    for d in complete():
        meta=data(d/'done.json')
        if meta.get('kind') not in ('time','cap','tile32','tile128','pages'):continue
        model,kind,block=[meta[k] for k in ('model','kind','block')]
        req=group(read(d/'requests.csv'),['work','rep','B','L'])
        for w in read(d/'waves.csv'):
            work=w['work'];B=int(w['B']);L=int(w['L']);rep=int(w['rep']);n=int(w['tokens']);z=req[work,w['rep'],w['B'],w['L']]
            h=tuple((r['input_sha'],r['output_sha']) for r in sorted(z,key=lambda r:int(r['index'])))
            wall=(int(w['end'])-int(w['begin']))/1e6
            u=dict(model=model,policy=kind,block=block,work=work,B=B,L=L,rep=rep,tokens=n,wave_ms=wall,tok_s=B*n*1000/wall,ttft_ms=med([(int(r['first'])-int(w['begin']))/1e6 for r in z]),tpot_ms=med([(int(r['last'])-int(r['first']))/1e6/(n-1) for r in z]),cached_tokens=sum(int(r['cached'] or 0) for r in z))
            jobs[model,kind,block,work,B,L,rep]=(u,h);waves.append(u)
        for t in read(d/'tools.csv'):
            agents.append(dict(model=model,policy=kind,block=block,rep=t['rep'],agent_ms=(int(t['end'])-int(t['start']))/1e6,tool_ms=(int(t['tool_end'])-int(t['tool_begin']))/1e6,indexed=t['indexed'],hits=t['hits'],query_sha=t['query_sha'],tool_sha=t['tool_sha']))
    for (m,k,b,w,B,L,rep),(u,h) in jobs.items():
        tag=None;cos=None
        if k in ('cap','tile32','tile128') and w=='independent':
            tag=k;cos=(m,'time',b,w,B,L,rep)
        elif k=='time' and w.startswith('prefix_hot'):
            tag='cached prefix';cos=(m,'time',b,w.replace('_hot','_cold'),B,L,rep)
        elif k=='time' and m=='fp8' and w=='independent':
            tag='FP8 vs BF16';cos=('llama','time',b,w,B,L,rep)
        if cos is None or cos not in jobs:continue
        base,g=jobs[cos]
        pairs.append(dict(model=m,method=tag,block=b,B=B,L=L,work=w,rep=rep,equal_input=sum(a[0]==v[0] for a,v in zip(g,h)),equal_output=sum(a[1]==v[1] for a,v in zip(g,h)),outputs=len(h),before_ms=base['wave_ms'],after_ms=u['wave_ms'],speed=base['wave_ms']/u['wave_ms'],ttft_gain_ms=base['ttft_ms']-u['ttft_ms'],tpot_gain_ms=base['tpot_ms']-u['tpot_ms'],baseline_cached=base['cached_tokens'],method_cached=u['cached_tokens']))
    write('requests_by_wave.csv',waves);write('causal_pairs.csv',pairs);write('agent_trials.csv',agents)
    # Rep 0 is a shape's first measured independent wave and can include compilation.
    stable=[r for r in pairs if r['rep']==1 or r['method']=='cached prefix']
    write('causal.csv',stats(stable,['model','method','work','B','L'],['speed','before_ms','after_ms','ttft_gain_ms','tpot_gain_ms','baseline_cached','method_cached','equal_input','equal_output','outputs']))
    write('serving.csv',stats([r for r in waves if r['policy']=='time' and (r['work']!='independent' or r['rep']==1)],['model','work','B','L'],['wave_ms','ttft_ms','tpot_ms','tok_s','cached_tokens']))
    write('agent.csv',stats([r for r in agents if r['policy']=='time'],['model'],['agent_ms','tool_ms','hits','indexed']))
    return waves

def routes():
    a=[];e=[];grid=[]
    paths=complete('granite_*')
    status={p:(data(p/'done.json'),'complete') for p in paths}
    for b in range(3):
        if any(p.name==f'granite_routes_{b}' for p in paths):continue
        # The route writer closes the full CSV before the separately timed replay starts.
        candidates=sorted(R.glob(f'granite_routes_{b}*'))
        for p in candidates:
            trace=read(p/'routes.csv')
            if not trace or not (p/'moe_meta.json').is_file():continue
            occurrences=group(trace,['B','stage','step','N','K'])
            if any({int(r['layer_occurrence']) for r in rs}!=set(range(1,25)) for rs in occurrences.values()):continue
            if {int(r['B']) for r in trace if r['stage']=='single-token'}!={1,8,16}:continue
            if not any(int(r['B'])>=24 for r in trace):continue
            paths.append(p);status[p]=({'block':b,'kind':'routes'},'route capture complete; later replay incomplete')
            break
    for d in paths:
        meta,scope=status[d]
        for r in read(d/'routes.csv'):
            hist=json.loads(r['expert_counts']);post=int(r['postpad']);t=int(r['T']);n=int(r['N']);k=int(r['K']);assert sum(hist)==t
            a.append(dict(block=meta['block'],capture_scope=scope,run=d.name,**r,padded_rows=post-t,tile_factor=float(r['tile_flop'])/float(r['useful_flop']),empty_ctas=int(r['grid'])-int(r['live_ctas']),max_expert=max(hist),weight_rowtile_bytes=int(r['live_ctas'])*int(r['BN'])*k*2))
        if scope!='complete':continue
        for r in read(d/'expert_events.csv'):e.append(dict(block=meta['block'],**r))
        for r in read(d/'grid_changes.csv'):grid.append(dict(block=meta['block'],policy=meta['kind'],**r))
    write('route_work.csv.gz',a);write('route_summary.csv',stats(a,['B','stage','N','K'],['active','T','postpad','padded_rows','tile_factor','grid','live_ctas','empty_ctas','unique_weight_bytes','weight_rowtile_bytes','max_expert']))
    write('expert_replay.csv',stats(e,['B','stage','N','K','mode','policy'],['us','grid']));write('launch_envelopes.csv',grid)

def pages():
    results=[]
    for d in complete('llama_pages_*'):
        for key,z in group(read(d/'pages.csv'),['work','rep','B','L','step']).items():
            row=dict(zip(['work','rep','B','L','step'],key))
            for j in range(len(json.loads(z[0]['block_ids']))):
                lists=[json.loads(r['block_ids'])[j] for r in z];ids=[i for seq in lists for i in seq];common=set.intersection(*(set(seq) for seq in lists))
                results.append(dict(row,block=data(d/'done.json')['block'],kv_group=j,requests=len(z),page_refs=len(ids),distinct_pages=len(set(ids)),all_rows_share=len(common),alias_refs=len(ids)-len(set(ids))))
    write('physical_pages.csv',results)
def dsa():
    trials=[];stage=[];checks=[]
    for p in complete('dsa_chain_*'):
        for key,z in group(read(p/'chain.csv'),['block','B','L','pct','G','cache','selector','rep']).items():
            by={r['method']:float(r['us']) for r in z};assert set(by)==set('ABCD')
            for m,t in by.items():trials.append(dict(zip(['block','B','L','pct','G','cache','selector','rep'],key),method=m,us=t,speed_vs_shared=by['B']/t))
        stage.extend(read(p/'stages.csv'));checks.extend(read(p/'correct.csv'))
    write('dsa_pairs.csv',trials);write('dsa_chain.csv',stats(trials,['B','L','pct','G','cache','selector','method'],['us','speed_vs_shared']))
    write('dsa_stages.csv',stats(stage,['B','L','pct','G','method'],['gather','score','assembly','select','map','mla']))
    write('dsa_correct.csv',checks)
def spec():
    trials=read(Path('tables/spec_trials.csv'));out=[]
    for key,z in group(trials,['client','case','block','rep']).items():
        by={x['mode']:x for x in z}
        if set(by)!=set(['ngram','native']):continue
        n,v=by['native'],by['ngram'];p=float(v['proposed']);a=float(v['accepted'])
        out.append(dict(zip(['client','case','block','rep'],key),proposed=p,accepted=a,rejected=int(v['rejected']),reject_pct=100*(p-a)/p if p else None,verifier_steps=int(v['steps']),baseline_steps=int(n['steps']),speed=float(n['wall'])/float(v['wall']),same_hashes=int(json.loads(n['outputs'])==json.loads(v['outputs']))))
    write('spec_pairs.csv',out);write('spec.csv',stats(out,['client','case'],['proposed','accepted','rejected','reject_pct','verifier_steps','baseline_steps','speed','same_hashes']))
if __name__=='__main__':timing();routes();pages();dsa();spec()
