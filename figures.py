"""Standalone data-driven paper figures. PDF and PNG are generated together."""
from summarize import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'savefig.bbox':'tight'})
F=Path('figures');F.mkdir(exist_ok=True)
colors=['#0072B2','#009E73','#E69F00','#999999']
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(F/(name+'.'+ext),dpi=250)
    plt.close(fig)
def ledger():
    rs=read(T/'device_ledger.csv')
    cases=['chat','burst','stagger','long','complex','agent']
    f,axs=plt.subplots(1,2,figsize=(8.5,3.2),layout='constrained')
    for ax,model in zip(axs,['llama','granite']):
        rows=[next(x for x in rs if x['model']==model and x['name']=='wave/'+k+'-0') for k in cases]
        bottom=np.zeros(len(rows));yy=np.arange(len(rows))
        for color,k,lab in zip(colors,['compute_only','compute+transfer','transfer_only','no_observed_activity'],['Kernel only','Kernel + copy','Copy only','No CUDA activity']):
            z=np.array([100*float(r[k])/float(r['wall_ms']) for r in rows]);ax.barh(yy,z,left=bottom,color=color,label=lab);bottom+=z
        ax.set_yticks(yy,cases);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel(('Llama 8B' if model=='llama' else 'Granite MoE 1B')+' · wave time (%)')
    h,l=axs[0].get_legend_handles_labels();f.legend(h,l,ncol=4,loc='outside lower center');save(f,'device')
def collision():
    f,(ax,bx)=plt.subplots(1,2,figsize=(8,3.15),layout='constrained')
    x=sorted([r for r in read(T/'collision.csv') if r['arm']=='collide'],key=lambda r:int(r['quota']));pos=np.arange(3)
    for j,(key,label,col) in enumerate([('critical_max_itl','Live request max ITL',colors[0]),('new_ttft','New requests TTFT',colors[2])]):
        ax.bar(pos+(j-.5)*.35,[float(r[key]) for r in x],width=.34,color=col,label=label)
    ax.set_xticks(pos,[r['quota'] for r in x]);ax.set_xlabel('Prefill budget (tokens/step)');ax.set_ylabel('Latency (ms)');ax.legend(fontsize=8)
    rs=read(T/'spec.csv');order=['code','copy','format']
    for j,mode in enumerate(['native','ngram']):
        z=[float(next(r for r in rs if r['case']==c and r['mode']==mode and r['client']=='multiprocess')['wall']) for c in order]
        bx.bar(pos+(j-.5)*.35,z,width=.34,color=colors[j],label=mode)
    bx.set_xticks(pos,order);bx.set_xlabel('96 output tokens per request');bx.set_ylabel('Wave time (ms)');bx.legend(fontsize=8,loc='lower left',bbox_to_anchor=(0,1.0),ncol=2);save(f,'controls')
def admission():
    rows=read(T/'no_activity_host_phase.csv');f,ax=plt.subplots(figsize=(6.5,2.8),layout='constrained')
    keys=[('llama','complex-0'),('llama','burst-0'),('granite','complex-0'),('granite','burst-0')]
    data=[next(r for r in rows if (r['model'],r['wave'])==k) for k in keys]
    pos=np.arange(len(keys));bottom=np.zeros(4)
    for k,label,col in [('idle_admission_ms','Inside add_request',colors[0]),('idle_inside_step_ms','Inside engine step',colors[2]),('idle_between_calls_ms','Between calls',colors[3])]:
        v=np.array([float(r[k]) for r in data]);ax.barh(pos,v,left=bottom,color=col,label=label);bottom+=v
    ax.set_yticks(pos,['Llama / cold JSON','Llama / burst','Granite / cold JSON','Granite / burst']);ax.invert_yaxis();ax.set_xlabel('No observed GPU activity (ms)');h,l=ax.get_legend_handles_labels();f.legend(h,l,ncol=3,loc='outside lower center',fontsize=8);save(f,'cold_admission')
def serving():
    rs=[r for r in read(T/'serving_waves.csv') if r['study']=='standard'];pairs=sorted(set((r['framework'],r['model']) for r in rs));f,ax=plt.subplots(figsize=(7.6,3.3),layout='constrained');xs=np.arange(len(pairs))
    for j,(arm,col) in enumerate(zip(['burst','steady','tools_shared','tools_disjoint'],colors)):
        rr=[next(r for r in rs if (r['framework'],r['model'])==pair and r['case']==arm) for pair in pairs]
        y=np.array([float(r['wave_ms']) for r in rr]);lo=np.array([float(r['wave_ms_block_lo']) for r in rr]);hi=np.array([float(r['wave_ms_block_hi']) for r in rr])
        ax.bar(xs+(j-1.5)*.20,y,.19,color=col,label=arm.replace('_',' '));ax.errorbar(xs+(j-1.5)*.20,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],fmt='none',ecolor='#202020',lw=.7,capsize=2)
    ax.set_xticks(xs,[('vLLM 0.34' if fw=='latest' else 'SGLang')+'\n'+fam for fw,fam in pairs]);ax.set_ylabel('HTTP wave completion (ms)');h,l=ax.get_legend_handles_labels();f.legend(h,l,ncol=4,loc='outside lower center',fontsize=8);save(f,'serving')
def recovery():
    pairs=read(T/'http_restore_pairs.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(7.7,3.25),layout='constrained',sharex=True,sharey=True)
    for ax,(name,lab) in zip([a,b],[('added_ttft','Restored request TTFT'),('added_join','Last token of all 9 requests')]):
        ax.axhline(0,color='#444444',lw=.8)
        for j,(state,legend) in enumerate([('1','Async on'),('0','Async off')]):
            for i,L in enumerate(['1025','8193']):
                v=[float(r[name]) for r in pairs if r['async_on']==state and r['L']==L]
                xx=i+(j-.5)*.33
                ax.scatter(xx+np.linspace(-.055,.055,len(v)),v,s=13,alpha=.64,color=colors[j],label=legend if i==0 else None)
                ax.plot([xx-.09,xx+.09],[np.median(v)]*2,color=colors[j],lw=2.5)
        ax.set_xticks([0,1],['128 MiB','1 GiB']);ax.set_title(lab,fontsize=10);ax.set_xlabel('Additional H2D bytes');ax.set_xlim(-.5,1.5)
    a.set_ylabel('Restore minus resident (ms)');h,l=a.get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=2);save(fig,'recovery')
if __name__=='__main__':ledger();collision();admission();serving();recovery()
