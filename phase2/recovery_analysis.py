"""Separate native delivery, legally ready boundaries, admission and observed consumption."""
from common import *
from graph_analysis import records
def first(z):return min(z,default=None)
def diff(a,b):return (b-a)/1e6 if a is not None and b is not None else None
def main():
    timeline=[];timing=[];checks=[];physical=[];transfers=[];hashes={}
    paths=sorted(p for p in R.glob('restore_*') if complete(p) and (p/'waves.json').exists())
    # Prefer job-ID-resolved repeats for the detailed split. Keep all original observations on disk.
    has_map={p.name.removesuffix('_mapped') for p in paths if p.name.endswith('_mapped')}
    for p in paths:
        if p.name in has_map:continue
        _,pol,kind,block,*_=p.name.split('_');block=int(block)
        gpu=records(p) if kind=='cupti' else []
        offset=0
        if gpu:
            anc=read(p/'anchors.csv');best=min(anc,key=lambda r:int(r['hi'])-int(r['lo']));offset=(int(best['hi'])+int(best['lo']))//2-int(best['cupti'])
        for v in content(p/'waves.json'):
            B,L,D,phase,rep,arm=[v[k] for k in ['B','L','D','phase','rep','arm']]
            key=dict(policy=pol,kind=kind,block=block,B=B,L=L,D=D,phase=phase,arm=arm,rep=rep)
            ev=v['events'];pub=v['pub'];arrival=v['arrival'];agent_end=max(t for r,n,t in pub if r=='summary')
            if kind=='timing':
                timing.append(dict(key,agent_ms=diff(arrival,agent_end),wave_ms=diff(v['start'],v['end']),tool_ms=diff(v['agent']['tool_start'],v['agent']['tool_end']),donor_ttft_ms=diff(arrival,first(t for r,n,t in pub if r=='p2donor0')),last_peer_ms=diff(v['start'],max(t for r,n,t in pub if r.startswith('peer')))))
                hashes[(pol,block,B,L,D,phase,arm,rep)]=v['hashes'];continue
            if arm!='restore':continue
            for i in range(D):
                rid='p2donor'+str(i)
                def match(s):return s==rid or s.startswith(rid+'-')
                def t0(name):return first(e['t'] for e in ev if e['name']==name and match(e['rid']))
                owners={e['job'] for e in ev if e['name']=='job_owner' and match(e['rid'])}
                dm=[x for x in v['dma'] if x['job'] in owners]
                dma_end=int((v['anchor_lo']+v['anchor_hi'])/2+max(x['end_ms'] for x in dm)*1e6) if dm else None
                event_end=dma_end
                dma_source='same-stream event after load' if dm else 'unobserved'
                if gpu:
                    ends=[]
                    for job in dm:
                        submit=next(x for x in ev if x['name']=='submitted' and int(x['rid'])==job['job'])
                        launched={x['corr'] for x in gpu if x['kind'] in ('runtime','driver') and submit['before']<=x['start']+offset<=submit['t']}
                        h2d=[x for x in gpu if x['kind']=='copy' and x['name']=='1' and x['corr'] in launched]
                        count=sum(int(x.get('bytes') or 0) for x in h2d)
                        physical_end=max((x['end']+offset for x in h2d),default=None)
                        transfers.append(dict(key,rid=rid,job=job['job'],expected_bytes=job['bytes'],matched_h2d_bytes=count,matched_copies=len(h2d),activity_end=physical_end))
                        if count==job['bytes'] and physical_end is not None:ends.append(physical_end)
                    if dm and len(ends)==len(dm):
                        dma_end=max(ends);dma_source='byte-matched activity'
                poll=max((e['t'] for e in ev if e['name']=='polled' and int(e['rid']) in owners),default=None)
                notice=t0('worker_notice');normal=t0('normal_receipt');early=t0('forwarded_receipt')
                receipt=early if early is not None else normal;admit=t0('admit')
                legal=first(e['t'] for e in ev if e['name']=='schedule_entry' and any(match(r) for r in e['eligible']))
                starts=[e['start'] for e in ev if e['name']=='execute_return' and any(match(r) for r in e['rid'].split(','))]
                worker=first(starts);forward=first(e['t'] for e in ev if e['name']=='forward_boundary' and match(e['rid']))
                gpu_use=None
                if gpu and worker is not None:
                    call=next(e for e in ev if e.get('start')==worker and e['name']=='execute_return')
                    apis={r['corr'] for r in gpu if r['kind'] in ('driver','runtime') and worker<=r['start']+offset<=call['t']}
                    consumers=[r for r in gpu if r['kind']=='kernel' and r['corr'] in apis and any(s in r['name'].lower() for s in ('flash_fwd','flashattn','flashattn','flash_attention','flashattn','flash::','fmha','flashinfer','flash_fwd','flashfwd'))]
                    if consumers:
                        chosen=min(consumers,key=lambda r:r['start']);gpu_use=chosen['start']+offset
                        physical.append(dict(key,rid=rid,kernel=chosen['name'],corr=chosen['corr'],stream=chosen['stream'],start_host_ns=gpu_use))
                row=dict(key,rid=rid,bytes=sum(x['bytes'] for x in dm) if dm else None,jobs=len(dm),anchor_uncertainty_us=(v['anchor_hi']-v['anchor_lo'])/2e3,arrival=arrival,physical_marker=dma_end,worker_poll=poll,worker_notice=notice,normal_receipt=normal,receipt=receipt,legal_entry=legal,schedule_return=admit,worker_execute=worker,worker_pre_forward=forward,first_attention=gpu_use,
                    dma_to_poll_ms=diff(dma_end,poll),poll_to_notice_ms=diff(poll,notice),notice_to_receipt_ms=diff(notice,receipt),receipt_to_legal_ms=diff(receipt,legal),legal_to_admit_ms=diff(legal,admit),notice_to_admit_ms=diff(notice,admit),dma_to_admit_ms=diff(dma_end,admit),admit_to_gpu_ms=diff(admit,gpu_use),agent_ms=diff(arrival,agent_end))
                ticks=[e['t'] for e in ev if e['name']=='schedule_entry' and notice is not None and e['t']>=notice]
                tick=min(ticks,default=None)
                row.update(first_tick_after_notice=tick,notice_to_tick_ms=diff(notice,tick),tick_to_admit_ms=diff(tick,admit),prior_ticks=sum(t<legal for t in ticks) if legal is not None else None)
                row.update(dma_source=dma_source,post_dma_event=event_end,arrival_to_admit_ms=diff(arrival,admit),admit_to_dma_ms=diff(admit,dma_end),dma_to_gpu_ms=diff(dma_end,gpu_use))
                timeline.append(row)
    for (pol,b,B,L,D,phase,arm,r),values in hashes.items():
        other=hashes.get(('native',b,B,L,D,phase,arm,r));resident=hashes.get((pol,b,B,L,D,phase,'resident',r))
        if other:checks.append(dict(policy=pol,block=b,B=B,L=L,D=D,phase=phase,arm=arm,rep=r,requests=len(values),cross_policy_equal=sum(other.get(k)==v for k,v in values.items()),paired_resident_equal=sum(resident.get(k)==v for k,v in values.items()) if resident else ''))
    write('restore_events.csv',timeline);write('restore_wave_trials.csv',timing);write('restore_ids.csv',checks);write('first_kv_consumer.csv',physical);write('physical_copies.csv',transfers)
    aggregate('restore_control',timeline,['policy','kind','B','L','D','phase'],['dma_to_poll_ms','poll_to_notice_ms','notice_to_receipt_ms','receipt_to_legal_ms','legal_to_admit_ms','notice_to_admit_ms','dma_to_admit_ms','admit_to_gpu_ms','notice_to_tick_ms','tick_to_admit_ms','prior_ticks','bytes','anchor_uncertainty_us'])
    aggregate('restore_timing',timing,['policy','B','L','D','phase','arm'],['agent_ms','wave_ms','tool_ms','donor_ttft_ms','last_peer_ms'])
    contrast=[]
    for keys,z in grouped(timing,['B','L','D','phase','arm','block','rep']).items():
        by={v['policy']:v for v in z}
        if 'native' not in by:continue
        for pol,v in by.items():
            g=by['native'];contrast.append(dict(zip(['B','L','D','phase','arm','block','rep'],keys),policy=pol,agent_speedup=g['agent_ms']/v['agent_ms'],wave_speedup=g['wave_ms']/v['wave_ms'],donor_ttft_gain_ms=g['donor_ttft_ms']-v['donor_ttft_ms']))
    aggregate('restore_paired',contrast,['policy','B','L','D','phase','arm'],['agent_speedup','wave_speedup','donor_ttft_gain_ms'])
if __name__=='__main__':main()
