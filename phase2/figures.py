"""Rebuild all research figures from the published tables, in PDF and PNG."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path('phase2/figures');P.mkdir(parents=True,exist_ok=True)
colors=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#777777']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'savefig.bbox':'tight'})
def save(fig,k):
    for f in ['png','pdf']:fig.savefig(P/(k+'.'+f),dpi=300)
    plt.close(fig)
def table(n):return read(T/(n+'.csv')) if (T/(n+'.csv')).exists() else []
def sel(rows,**kw):return [r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
def point(ax,x,r,key,color,mark='o',label=None):
    mid,lo,hi=[float(r[key+s]) for s in ['','_lo','_hi']]
    ax.errorbar(x,mid,yerr=[[max(0,mid-lo)],[max(0,hi-mid)]],fmt=mark,capsize=3,color=color,label=label)
def figures():
    hist=table('phase1_reaudit');fig,ax=plt.subplots(figsize=(7.6,2.7),layout='constrained');xs=np.arange(len(hist));bottom=np.zeros(len(hist))
    for j,(k,label) in enumerate([('before_first_ms','Before first activity'),('in_graph_hull_ms','Inside replay spans'),('between_activities_outside_hulls_ms','Outside replay spans'),('after_last_ms','After last activity')]):
        v=np.array([float(r[k]) for r in hist]);ax.barh(xs,v,left=bottom,label=label,color=colors[j]);bottom+=v
    ax.set_yticks(xs,[('vLLM' if r['framework']=='latest' else 'SGLang')+' / '+r['model'] for r in hist]);ax.invert_yaxis();ax.set_xlabel('No observed GPU activity in original HTTP window (ms)');ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.52,-.29));save(fig,'phase1')
    data=table('performance');fig,axs=plt.subplots(1,2,figsize=(8.7,3.05),layout='constrained')
    for j,m in enumerate(['granite','qwen0.5','qwen1.5','llamafp8','llama']):
        rows=sorted(sel(data,model=m,interface='engine',framework='vllm',mode='native',kind='normal',L=1024),key=lambda v:int(v['B']))
        if not rows:continue
        axs[0].plot([int(r['B']) for r in rows],[float(r['tpot_ms']) for r in rows],marker='o',color=colors[j],label=m)
        for r in rows:point(axs[0],int(r['B']),r,'tpot_ms',colors[j],mark='none')
    axs[0].set_xlabel('Decode requests');axs[0].set_ylabel('TPOT (ms)');axs[0].set_xticks([1,8,16,32]);axs[0].legend(fontsize=8,ncol=2)
    for j,(fw,inter) in enumerate([('vllm','HTTP'),('vllm','engine'),('sglang','HTTP'),('sglang','engine')]):
        for i,m in enumerate(['granite','llama']):
            z=sel(data,model=m,framework=fw,interface=inter,mode='native',kind='normal',B=8,L=1024)
            if z:point(axs[1],i+(j-1.5)*.12,z[0],'tct_ms',colors[j],label=(fw+' '+inter) if i==0 else None)
    axs[1].set_xticks([0,1],['Granite','Llama 8B']);axs[1].set_xlim(-.45,1.45);axs[1].set_ylabel('B8 wave, 128 tokens/request (ms)');axs[1].legend(fontsize=8)
    save(fig,'serving')
    fig,axs=plt.subplots(1,2,figsize=(9,3.0),layout='constrained')
    data=table('micro')
    for j,mode in enumerate(['normal','graph','node']):
        z=sorted(sel(data,shape='chain',grid=1,rounds=8,mode=mode,stamps=0),key=lambda r:int(r['nodes']))
        axs[0].plot([int(r['nodes']) for r in z],[float(r['device_us']) for r in z],'o-',color=colors[j],label={'normal':'Events only','graph':'Whole-graph trace','node':'Per-node trace'}[mode])
    axs[0].set_xlabel('Serial kernel nodes, 1 CTA/node');axs[0].set_ylabel('CUDA event time (µs)');axs[0].legend(fontsize=8)
    graphs=table('graph_bounds')
    for i,m in enumerate(['granite','llama']):
        for j,mode in enumerate(['node','cupti']):
            z=[float(r['inner_blank_us']) for r in graphs if r['run'].startswith(m+'_native_'+mode+'_') and r['inner_blank_us']]
            if z:
                mid=statistics.median(z);axs[1].errorbar(i+(j-.5)*.17,mid,yerr=[[mid-min(z)],[max(z)-mid]],fmt='o',capsize=4,color=colors[j],label=['Nsight node','Standalone CUPTI'][j] if i==0 else None)
    axs[1].set_xlim(-.4,1.4);axs[1].set_xticks([0,1],['Granite','Llama 8B']);axs[1].set_ylabel('Blank inside model replay (µs/step)');axs[1].legend(fontsize=8);save(fig,'graphs')
    obs=table('restore_events');fig,axs=plt.subplots(1,2,figsize=(9.7,3.1),layout='constrained')
    labels=['DMA marker','Worker poll','Notice','Receipt','Legal boundary','Scheduled'];fields=['physical_marker','worker_poll','worker_notice','receipt','legal_entry','schedule_return']
    for j,pol in enumerate(['native','early','sync']):
        z=sel(obs,B=8,L=8193,phase=4,block=1,kind='chain',policy=pol,rid='p2donor0')
        if not z:continue
        r=z[0];zero=int(r['physical_marker']) if r['physical_marker'] else int(r['arrival'])
        y=[(int(r[k])-zero)/1e6 if r[k] else math.nan for k in fields]
        axs[0].plot(range(len(y)),y,'o-',ms=4,color=colors[j],label=pol)
    axs[0].set_xticks(range(len(labels)),labels,rotation=28,ha='right');axs[0].set_ylabel('After physical completion marker (ms)');axs[0].legend(fontsize=8);axs[0].set_title('Matched block 1 · 1 GiB')
    dat=table('restore_paired')
    for j,p in enumerate(['early','sync','budget']):
        z=sel(dat,policy=p,arm='restore',B=8,L=8193,phase=4)
        if z:
            for i,k in enumerate(['agent_speedup','wave_speedup']):point(axs[1],i+(j-1)*.16,z[0],k,colors[j],label=p if i==0 else None)
    axs[1].axhline(1,color='.5',lw=.9,ls='--');axs[1].set_xticks([0,1],['Agent completion','All requests']);axs[1].set_xlim(-.42,1.42);axs[1].set_ylabel('Speedup over native async');axs[1].legend(fontsize=8);save(fig,'restore')
    data=table('cta_cost')
    if data:
        fig,axs=plt.subplots(1,2,figsize=(8.3,2.9),layout='constrained')
        for j,k in enumerate(['native','marks']):
            for i,b in enumerate([1,8,32]):
                z=sel(data,B=b,proj=0,method=k)
                if z:point(axs[0],i+(j-.5)*.16,z[0],'us',colors[j],label=k if i==0 else None)
        axs[0].set_xticks([0,1,2],['B1','B8','B32']);axs[0].set_ylabel('Real expert GEMM (µs)');axs[0].legend()
        cta=table('cta')
        for j,pr in enumerate(['0','1']):
            z=sorted(sel(cta,proj=pr),key=lambda r:int(r['B']))
            axs[1].plot([int(r['B']) for r in z],[float(r['sm_body_area_pct']) for r in z],'o-',label='Projection '+pr,color=colors[j])
        axs[1].set_xticks([1,8,32]);axs[1].set_xlabel('Decode requests');axs[1].set_ylabel('SM time covered by CTA bodies (%)');axs[1].legend();save(fig,'ctas')
    crossover=table('crossover_paired_blocks')
    loads=[r for r in table('restore_events') if r['dma_source']=='byte-matched activity' and r['bytes']==str(2**30) and r['dma_to_gpu_ms']]
    if crossover and loads:
        fig,(replay,consume)=plt.subplots(1,2,figsize=(8.3,3.1),layout='constrained')
        for j,(model,label) in enumerate([('granite','Granite 1B'),('llama','Llama 8B')]):
            for n,r in enumerate(sel(crossover,model=model)):
                reference=float(r['before_us'])
                replay.plot(range(3),[100*(float(r[k])/reference-1) for k in ('before_us','on_us','after_us')],
                            color=colors[j],marker='o',ms=4,lw=1.1,alpha=.78,label=label if n==0 else None)
        replay.axhline(0,color='.6',lw=.7,ls='--')
        replay.set_xticks(range(3),['Before','CUPTI on','After'])
        replay.set_ylabel('Graph latency vs. before (%)')
        replay.set_title('Same frozen decode graph')
        replay.legend(loc='upper right',fontsize=8)
        for (b,),rr in sorted(grouped(loads,['block']).items()):
            by={r['policy']:r for r in rr}
            if not all(k in by for k in ('native','budget')):continue
            consume.plot([0,1],[float(by[k]['dma_to_gpu_ms']) for k in ('native','budget')],
                         'o-',color=colors[2],lw=1.1,ms=4,alpha=.72)
        consume.set_xticks([0,1],['Native async','1 GiB budget'])
        consume.set_xlim(-.24,1.24)
        consume.set_ylim(bottom=0)
        consume.set_ylabel('Last H2D end to first attention (ms)')
        consume.set_title('1 GiB KV restore · 8 online peers')
        save(fig,'causal_controls')
if __name__=='__main__':figures()
