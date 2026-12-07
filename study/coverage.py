"""Record independent process coverage, including missing counters and partial attempts."""
from common import *


def main():
    groups={
        'time and CUPTI':[f'{m}_{c}' for m in ('granite','llama','fp8') for c in ('time','trace')],
        'expert interventions':['granite_'+c for c in ('cap','routes','tile32','tile128')],
        'kernel counters':['ncu_'+m+'_'+p+'_'+u for m,u in [('llama','qkv'),('fp8','qkv'),('granite','expert'),('llama','attention')] for p in ('decode','prefill')],
        'DSA chain':['dsa_chain'],
        'page identity':['llama_pages','llama_aliast'],
        'equal-hit timing':['llama_alias'],
        'whole forward':['range_'+m+'_'+p for m in ('granite','llama','fp8') for p in ('prefill','decode')]+['range_llama_agent'],
        'equal-hit forward':['range_llama_private','range_llama_shared']}
    valid={r['run']:int(r['timed_rows']) for r in read(T/'counter_coverage.csv')}
    z=[]
    for group_name,items in groups.items():
        for cell in items:
            for b in range(3):
                ident=f'{cell}_{b}'
                done=(R/ident/'done.json').is_file()
                ok=done and (valid.get(ident,0)>0 if ident.startswith(('ncu_','range_')) else True)
                z.append(dict(group=group_name,cell=cell,block=b,run=ident,done=int(done),usable=int(ok)))
    write('coverage.csv',z)


if __name__=='__main__':
    main()
