"""Render figures only from the public CSV tables."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
F=P/'figures';F.mkdir(exist_ok=True,parents=True)
C=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#444444','#b6b6b6']
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'savefig.bbox':'tight','pdf.fonttype':42})
def save(fig,name):
    fig.savefig(F/(name+'.png'),dpi=300);fig.savefig(F/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
def err(ax,x,r,k,c,label=None):
    y=float(r[k]);lo=float(r[k+'_min']);hi=float(r[k+'_max'])
    ax.errorbar(x,y,yerr=[[max(0,y-lo)],[max(0,hi-y)]],fmt='o',color=c,capsize=3,label=label)
def cat(name):
    if name=='expert GEMM':return 'Experts'
    if name=='dense GEMM':return 'Dense GEMM'
    if name in ('attention','attention reduction'):return 'Attention'
    if name in ('router/combine','route/align'):return 'Route/combine'
    if name=='no observed activity':return 'GPU blank'
    if name in ('AST subprocess','between calls'):return 'Tool / transitions'
    if name=='quantize/scale':return 'Quantization'
    return 'Other / overlap'
def plot():
    exp=read(T/'exposure_blocks.csv');ag=read(T/'agent_partitions.csv')
    fig,ax=plt.subplots(figsize=(8.2,3.4),layout='constrained');names=['BF16 Llama','FP8 Llama','Granite MoE'];labels=[];data0=[]
    for label,m in zip(names,['llama','fp8','granite']):
        for workload,src in [('Independent',where(exp,model=m,work='independent')),('Agent',where(ag,model=m))]:
            b=group(src,['block'])
            if not b:continue
            total=Counter()
            for rs in b.values():
                for r in rs:total[cat(r['family'])]+=float(r['pct_window'])/len(b)
            assert abs(sum(total.values())-100)<.01;labels.append(label+' · '+workload);data0.append(total)
    bot=np.zeros(len(labels))
    for j,k in enumerate(['Dense GEMM','Experts','Attention','Route/combine','Quantization','Tool / transitions','Other / overlap','GPU blank']):
        vs=np.array([x[k] for x in data0]);ax.barh(np.arange(len(bot)),vs,left=bot,label=k,color=C[j]);bot+=vs
    ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Share of traced wall time (%) · mean of process-level shares')
    ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.44,-.22),fontsize=8);save(fig,'time')
    q=read(T/'qkv.csv')
    if q:
        fig,(a,b)=plt.subplots(1,2,figsize=(8.5,3.05),layout='constrained')
        labs=[r['model']+' '+r['phase'] for r in q];xx=np.arange(len(q));a.bar(xx,[float(r['exec_ratio']) if r.get('exec_ratio') else np.nan for r in q],color=C[0]);a.axhline(1,ls='--',lw=.8,color='.3');a.set_ylabel('Tensor ops / useful QKV FLOPs')
        for i,r in enumerate(q):
            for j,(key,title) in enumerate([('hbm_to_weight','HBM read'),('l2_to_weight','L2 read requests')]):
                if r.get(key):err(b,i+.17*(j-.5),r,key,C[j],title if i==0 else None)
        b.set_ylabel('Read bytes / stored QKV weight bytes');b.legend(fontsize=8)
        for ax in [a,b]:ax.set_xticks(xx,labs,rotation=23,ha='right');ax.set_ylim(bottom=0)
        save(fig,'qkv')
    z=read(T/'route_summary.csv');z=[r for r in z if r['stage']=='single-token' and r['N']=='1024' and r['K']=='1024']
    ca=read(T/'causal.csv')
    if z:
        fig,(a,b)=plt.subplots(1,2,figsize=(8.5,3.0),layout='constrained');z.sort(key=lambda r:int(r['B']))
        xx=np.arange(len(z));a.bar(xx,[float(r['T']) for r in z],color=C[0],label='Routed rows')
        a.bar(xx,[float(r['padded_rows']) for r in z],bottom=[float(r['T']) for r in z],color=C[4],label='Masked/padded rows')
        a.set_xticks(xx,[r['B'] for r in z]);a.set_xlabel('Active decode requests');a.set_ylabel('Rows in active expert tiles');a.legend(fontsize=8)
        for j,k in enumerate(['cap','tile32','tile128']):
            for i,bs in enumerate([1,8,16,32]):
                rows=where(ca,model='granite',method=k,B=bs,work='independent')
                if rows:err(b,i+(j-1)*.13,rows[0],'speed',C[j],k if i==0 else None)
        b.axhline(1,ls='--',lw=.8,color='.3');b.set_xticks(range(4),['1','8','16','32']);b.set_xlabel('Decode batch (1K prompt, 48 outputs)');b.set_ylabel('Whole-wave speedup vs. native');b.legend(fontsize=8)
        save(fig,'experts')
    ds=read(T/'dsa_chain.csv');spec=where(read(T/'spec.csv'),client='multiprocess',case='code')
    if ds:
        fig,(a,b)=plt.subplots(1,2,figsize=(8.8,3.15),layout='constrained')
        shapes=[(8,16384,100),(8,65536,75),(16,65536,100),(32,131072,75)]
        for i,(bs,l,pct) in enumerate(shapes):
            for j,mode in enumerate(['warm','cold','layer']):
                row=where(ds,B=bs,L=l,pct=pct,cache=mode,method='D',selector='fi')
                if row:err(a,i+(j-1)*.14,row[0],'speed_vs_shared',C[j],mode if i==0 else None)
        a.axhline(1,ls='--',lw=.8,color='.3');a.set_xticks(range(4),[f'{bs}/{l//1024}K/{pct}%' for bs,l,pct in shapes],rotation=22,ha='right');a.set_ylabel('Sparse layer Q2/Q1 speedup');a.legend(fontsize=8)
        dense=read(T/'alias.csv')
        for i,r in enumerate(dense):
            for j,k in enumerate(['speed','decode_speed']):
                err(b,i+(j-.5)*.15,r,k,C[j],['Whole wave','Post-first token'][j] if i==0 else None)
        b.axhline(1,ls='--',lw=.8,color='.3');b.set_xticks(range(len(dense)),[f"{r['B']}/{int(r['L'])//1024}K" for r in dense]);b.set_ylabel('Dense shared/private page speedup');b.set_xlabel('Batch / prompt length');b.legend(fontsize=8)
        save(fig,'reuse')
    full=read(T/'whole_forward.csv')
    alias=read(T/'alias_traffic.csv')
    decode=[r for model in ('llama','fp8','granite') for r in where(full,model=model,phase='decode')]
    if len(decode)==3 and len(alias)==3:
        fig,(a,b)=plt.subplots(1,2,figsize=(9.0,3.3),layout='constrained')
        x=np.arange(len(decode))
        for j,(field,scale,label) in enumerate([('dram_read',1e9,'HBM read'),('l2_read_sectors',1e9/32,'L2 read sectors')]):
            for i,r in enumerate(decode):
                center=float(r[field])/scale
                bounds=[[center-float(r[field+'_min'])/scale],[float(r[field+'_max'])/scale-center]]
                a.bar(i+(j-.5)*.34,center,width=.32,color=C[j],label=label if i==0 else None)
                a.errorbar(i+(j-.5)*.34,center,yerr=bounds,color='black',capsize=3,fmt='none',lw=.8)
        a.set_xticks(x,['Llama BF16','Llama FP8','Granite MoE']);a.set_ylabel('Read traffic per decode forward (GB)');a.legend(fontsize=8)
        alias=sorted(alias,key=lambda r:int(r['block']))
        for j,(field,scale,label) in enumerate([('aliased_prefix_logical_bytes',1,'Alias footprint'),('delta_dram_read',1,'HBM read saved'),('delta_l2_read_sectors',32,'L2 reads saved')]):
            b.bar(x+(j-1)*.25,[float(r[field])*scale/1e9 for r in alias],width=.23,color=C[j],label=label)
        b.set_xticks(x,['Run 1','Run 2','Run 3']);b.set_ylabel('Private minus shared, B8/3072 (GB)')
        b.margins(y=.24);b.legend(fontsize=8,ncol=3,loc='upper center',columnspacing=.8,handlelength=1)
        save(fig,'forward_traffic')
    controls=read(T/'attention_control.csv')
    if controls:
        fig,(a,b)=plt.subplots(1,2,figsize=(9,3.1),layout='constrained')
        mathrows=read(T/'selected_math.csv')
        codes=[('expert gate/up','MoE gate/up'),('expert down','MoE down'),('attention main (one selected kernel)','FA3 main')]
        for i,(op,title) in enumerate(codes):
            for j,phase in enumerate(('prefill','decode')):
                sel=where(mathrows,operator=op,phase=phase)
                if sel:err(a,i+(j-.5)*.14,sel[0],'ops_per_logical',C[j],phase if i==0 else None)
        a.axhline(1,color='.4',ls='--',lw=.8);a.set_xticks(range(len(codes)),[x[1] for x in codes])
        a.set_ylabel('Issued tensor ops / useful dot FLOPs');a.legend(fontsize=8)
        shapes=[('1','1024'),('8','1024'),('8','3072'),('16','1024')]
        for i,(bs,length) in enumerate(shapes):
            for j,field in enumerate(('speed','tpot_speed')):
                sel=where(controls,arm='fi_simt',reference='fi_tc',B=bs,L=length)
                if sel:err(b,i+(j-.5)*.14,sel[0],field,C[j],('Whole wave','TPOT')[j] if i==0 else None)
        b.axhline(1,color='.4',ls='--',lw=.8);b.set_xticks(range(4),[bs+'/'+str(int(l)//1024)+'K' for bs,l in shapes])
        b.set_xlabel('Batch / context');b.set_ylabel('FlashInfer CUDA-core / Tensor-core speedup')
        b.legend(fontsize=8);save(fig,'attention_control')

if __name__=='__main__':plot()
