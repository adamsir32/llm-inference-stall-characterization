"""Regenerate the measurement tables embedded in REPORT.md from the released event data."""
from pathlib import Path
from collections import Counter
import re,statistics as st
from summarize import read,T,groups
report=Path('REPORT.md')
def fmt(x):return f'{float(x):,.2f}'
def table(cols,rows):
    return '\n'.join(['|'+'|'.join(cols)+'|','|'+'|'.join('---' for _ in cols)+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])
def insert(key,cols,rows):
    global doc
    pattern=f'(<!-- {key} -->).*?(<!-- end {key} -->)'
    doc,n=re.subn(pattern,lambda m:m[1]+'\n\n'+table(cols,rows)+'\n\n'+m[2],doc,flags=re.S)
    assert n==1,key
fw={'sglatest':'SGLang 1.0','latest':'vLLM 0.34'}
doc=report.read_text(encoding='utf-8')
http=read(T/'serving_waves.csv');rq=read(T/'serving_requests.csv')
res=[]
for r in http:
    if (r['study'],r['case'])!=('standard','burst'):continue
    q=next(q for q in rq if all(q[k]==r[k] for k in ['framework','model','study','case']) and q['role']=='target')
    row=[fw[r['framework']],r['model'],fmt(r['wave_ms'])+' ['+fmt(r['wave_ms_block_lo'])+', '+fmt(r['wave_ms_block_hi'])+']',fmt(q['ttft']),fmt(q['tpot']),fmt(r['tokens_s'])]
    res.append(row)
insert('serving',['HTTP 服务','模型','波次 ms [三批中位范围]','请求 0 TTFT ms','TPOT ms','输出 token/s'],res)
res=[]
for r in read(T/'serving_device.csv'):
    res.append([fw[r['framework']],r['model'],r['kernels'],fmt(r['window_ms']),fmt(r['compute']),fmt(r['transfer']),fmt(r['compute+transfer']),fmt(r['no_observed_activity']),fmt(100*float(r['no_observed_activity'])/float(r['window_ms']))+'%'])
insert('device',['服务','模型','kernel 数','窗口 ms','仅计算','仅传输','重叠','未见设备活动','占窗口'],res)
res=[]
for r in read(T/'engine_requests.csv'):
    if r['mode']=='graph' and r['case'] in ('chat','code','long','stagger','prefix_cold','prefix_hot','burst'):
        w=next(v for v in read(T/'engine_waves.csv') if all(v[k]==r[k] for k in ['model','mode','case']))
        res.append([r['model'],r['case'],r['n'],fmt(r['ttft']),fmt(r['tpot']),fmt(r['max_publish_gap']),fmt(w['tokens_s'])])
insert('workloads',['模型','工况','请求数','TTFT ms','TPOT ms','请求内最大发布间隔的中位数 ms','输出 token/s'],res)
res=[]
steps=read(T/'host_steps.csv.gz')
for k,v in groups(steps,['model','mode']).items():
    res.append([*k,len(v),*[fmt(sum(float(y[m]) for y in v)) for m in ['wall','thread_run','runqueue','other_wait']]])
insert('host',['模型','执行模式','step 数','step 墙钟总 ms','主线程运行','运行队列','其余等待与采样残差'],res)
res=[]
for k,vec in groups([r for r in http if r['study']=='standard'],['framework','model']).items():
    vs={r['case']:r for r in vec}
    res.append([fw[k[0]],k[1],*[fmt(vs[c][m]) for m,c in [('wave_ms','burst'),('wave_ms','tools_shared'),('wave_ms','tools_disjoint'),('join_ms','tools_shared'),('join_ms','tools_disjoint')]]])
insert('tools',['服务','模型','无工具 HTTP ms','同核 HTTP','分核 HTTP','同核 join','分核 join'],res)
res=[]
for r in read(T/'native_restore.csv'):
    res.append([r['L'],r['arm'],r['n'],fmt(r['copied_MiB']),fmt(r['ttft']),fmt(r['obs_to_notice']) if r['obs_to_notice'] else '—',fmt(r['notice_to_admit']) if r['notice_to_admit'] else '—',fmt(r['peer_mismatch'])])
insert('restore',['提示 token 数','缓存状态','波次','实搬 MiB','恢复请求 TTFT ms','事件观察至通知 ms','通知至首次调度 ms','同波普通请求输出失配数中位数'],res)
res=[]
for r in read(T/'gap_families.csv')[:12]:
    res.append([r['model'],r['previous'],r['following'],r['linked_api'] or 'Unknown',r['count'],fmt(r['sum_ms']),fmt(float(r['max_us'])/1000)])
insert('unknown',['模型','前一活动','后一活动','关联 CPU API','次数','累计 ms','单次最长 ms'],res)
res=[]
for r in read(T/'http_restore.csv'):
    res.append(['异步' if r['async_on']=='1' else '同步',r['L'],r['arm'],fmt(r['load_MiB']),fmt(r['ttft']),fmt(r['join'])+' ['+fmt(r['join_block_lo'])+', '+fmt(r['join_block_hi'])+']'])
insert('endrestore',['原生调度','提示 token','缓存状态','整波 H2D MiB','HTTP donor TTFT ms','九请求最后 token ms [三批范围]'],res)
report.write_text(doc,encoding='utf-8')
