"""Compare already-warm equal logical requests with either identical or private physical page IDs."""
from common import *
def main():
    seen=[];audit=[];traffic=[]
    for p in complete('llama_alias*'):
        meta=data(p/'done.json');ws=read(p/'waves.csv');rq=group(read(p/'requests.csv'),['work','rep','B','L'])
        if meta['kind']=='alias':
            for key,z in group(ws,['rep','B','L']).items():
                results={}
                for w in z:
                    name=w['work'];q=rq[name,*key]
                    results[name]=(int(w['end'])-int(w['begin']),med([(int(r['last'])-int(r['first']))/(int(r['tokens'])-1) for r in q]),[int(r['cached']) for r in q],[r['input_sha'] for r in q],[r['output_sha'] for r in q])
                sh,pt=(results[x] for x in ['alias_shared','alias_private'])
                seen.append(dict(block=meta['block'],rep=key[0],B=key[1],L=key[2],speed=pt[0]/sh[0],decode_speed=pt[1]/sh[1],shared_ms=sh[0]/1e6,private_ms=pt[0]/1e6,shared_tpot_ms=sh[1]/1e6,private_tpot_ms=pt[1]/1e6,shared_cached=sum(sh[2]),private_cached=sum(pt[2]),equal_cache=int(sh[2]==pt[2]),equal_input=int(sh[3]==pt[3]),num_equal_outputs=sum(x==y for x,y in zip(sh[4],pt[4]))))
        elif meta['kind']=='aliast':
            for key,z in group(read(p/'pages.csv'),['work','B','L','step']).items():
                pagecfg=data(p/'page_config.json')
                tabs=[json.loads(x['block_ids'])[0] for x in z]
                flat=[i for row in tabs for i in row];shared=set.intersection(*(set(t) for t in tabs))
                audit.append(dict(block=meta['block'],work=key[0],B=key[1],L=key[2],step=key[3],rows=len(tabs),refs=len(flat),unique=len(set(flat)),allrows=len(shared),block_size=pagecfg['block_size']))
    whole=read(T/'whole_forward_trials.csv')
    for (bl,),z in group([r for r in whole if r['phase'] in ('private','shared')],['block']).items():
        by={r['phase']:r for r in z}
        if len(by)!=2:continue
        one,two=by['shared'],by['private']
        row=dict(block=bl)
        for k in ['dram_read','dram_write','l2_read_sectors','l1_return_sectors','bf16_tensor_ops','duration_ns','scheduled','kv_req_bytes_once']:
            if one[k] and two[k]:
                row['shared_'+k]=one[k];row['private_'+k]=two[k];row['delta_'+k]=float(two[k])-float(one[k])
        traffic.append(row)
    write('alias_pairs.csv',seen);write('alias.csv',stats(seen,['B','L'],['speed','decode_speed','shared_ms','private_ms','shared_tpot_ms','private_tpot_ms','shared_cached','private_cached','equal_cache','equal_input','num_equal_outputs']))
    write('alias_pages.csv',audit);write('alias_traffic.csv',traffic)
if __name__=='__main__':main()
