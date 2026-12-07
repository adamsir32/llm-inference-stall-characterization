"""Measure uninstrumented chains and stage-marked CUDA graphs in separate replays."""
from operators import *
import argparse,gc,time,sys,statistics
torch.backends.cuda.matmul.allow_tf32=False
def cells():
    shapes={(b,65536,75,min(b,8)) for b in [2,4,8,16,32]}
    shapes|={(8,l,p,8) for l in [16384,32768,65536,131072] for p in [0,25,50,75,100]}
    shapes|={(16,65536,75,g) for g in [2,4,8,16]}
    shapes|={(32,131072,100,16),(32,131072,75,16),(2,16384,100,2)}
    return sorted(shapes)
def valid(c,key,seed):
    base=c.pieces('B')[0];assert torch.isfinite(base).all()
    goldids=c.select_seg(base);yg=c.mla(c.mapping(goldids)).clone()
    yrel=lambda u,v:float((u.float()-v.float()).norm()/v.float().norm().clamp_min(1e-9))
    row=seed%c.B
    tab=c.bt[row].long();blob=c.bp[tab].view(-1,8448)
    k=blob[:,:8192].contiguous().view(fp).reshape(-1,128);sc=blob[:,8192:].contiguous().view(torch.float32).flatten()
    ref=torch.cat([((k[j:j+2048].float()@c.q[row].float().T).relu()*c.w[row]).sum(1)*sc[j:j+2048] for j in range(0,c.L,2048)])
    referr=yrel(base[row],ref);assert referr<.001
    for method in ['A','B','C','D','O']:
        c.prepare(method);parts=c.pieces(method);lg=torch.cat(parts,1) if len(parts)>1 else parts[0]
        err=(lg-base).abs().amax(1);rel=yrel(lg,base);assert rel<.001 and torch.isfinite(lg).all(),(rel,method)
        cut=lg.topk(c.K,sorted=False).values.amin(1)
        for sel in ['full','local','fi']:
            if sel=='fi':
                phys=c.select_map(lg)
                # The same physical prefix page can occur in several requests. Invert each row separately.
                inv=torch.empty(c.B,c.P,device=D,dtype=torch.int32);inv.scatter_(1,c.table.long(),torch.arange(c.pages,device=D,dtype=torch.int32).expand(c.B,-1))
                ids=inv.gather(1,(phys//64).long())*64+phys%64
            else:
                ids=c.merge(*c.local_cands(parts)) if sel=='local' else c.select_seg(lg)
                phys=c.mapping(ids)
            assert (ids>=0).all() and (ids<c.L).all() and (ids.sort().values.diff(dim=1)>0).all()
            assert (lg.gather(1,ids.long()).amin(1)>=cut).all(),(method,sel)
            assert torch.equal(phys,c.mapping(ids))
            thresh=base.topk(c.K,sorted=False).values.amin(1);slack=thresh-base.gather(1,ids.long()).amin(1)
            assert (slack<=2*err+2e-6).all()
            y=c.mla(phys);heads=[0,37,91,127];kv=c.unpack(c.kv.view(-1,656)[phys[row].long()])
            expected=torch.softmax(c.mq[row,heads].float()@kv.T*MODEL_SCALE,-1)@kv[:,:512]
            mlaerr=yrel(y[row,0,heads],expected);assert mlaerr<.025 and torch.isfinite(y).all()
            matched=(ids.sort().values==goldids.sort().values).all(1)
            if matched.any():assert yrel(y[matched],yg[matched])<.025
            write('correct',[dict(**key,method=method,select=sel,score_rel=rel,max_score_abs=float(err.max()),ref_row=row,ref_score_rel=referr,max_cut_slack=float(slack.max()),exact_set_rows=int(matched.sum()),rows=c.B,mla_ref_rel=mlaerr,mla_vs_base_rel=yrel(y,yg))])
class Replay:
    def __init__(self,fn,n=0):
        self.m=[torch.cuda.Event(enable_timing=True,external=True) for i in range(n)]
        fn(self.m or None);torch.cuda.synchronize()
        self.g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):self.output=fn(self.m or None)
        self.g.replay();torch.cuda.synchronize()
    def run(self):self.g.replay()
def campaign(block,small=False):
    rng=random.Random(501+block);shapes=cells() if not small else [(4,16384,75,4)];rng.shuffle(shapes)
    flush=torch.zeros(256*2**20,device=D,dtype=torch.uint8);a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for B,L,p,G in shapes:
        c=SharedCase(B,L,p,G,seed=271+block);key=dict(block=block,B=B,L=L,pct=p,G=G,P=c.PF,S=c.S)
        print('shape',B,L,p,G,flush=True);valid(c,key,block)
        write('pages',[dict(**key,unique_A=c.Atable.numel(),unique_B=c.nphys,index_page_B=c.bp.stride(0),logical_prefix=c.PF)])
        paths=[(m,s) for m in ['A','B','C','D','O'] for s in ['fi','full','local'] if s!='local' or (m in ('C','D','O') and 0<p<100)]
        graphs={(m,s):Replay(lambda e,m=m,s=s:c.chain(m,s,e)) for m,s in paths}
        shadow=Replay(lambda e:c.disturb())
        modes=['cold','warm','layer']
        trials=[(r,m,s,mode) for r in range(5) for m,s in paths for mode in modes];rng.shuffle(trials)
        rows=[]
        for r,m,s,mode in trials:
            g=graphs[m,s]
            if mode=='cold':flush.add_(1)
            elif mode=='layer':shadow.run()
            else:g.run()
            a.record();g.run();b.record();b.synchronize()
            rows.append(dict(**key,rep=r,method=m,select=s,cache=mode,us=1000*a.elapsed_time(b)))
        write('chains',rows)
        del g,graphs
        for m,s in paths:
            g=Replay(lambda e:c.chain(m,s,e),7);rows=[]
            for mode in modes:
                for r in range(3):
                    if mode=='cold':flush.add_(1)
                    elif mode=='layer':shadow.run()
                    else:g.run()
                    g.run();torch.cuda.synchronize()
                    dt=[1000*x.elapsed_time(y) for x,y in zip(g.m,g.m[1:])]
                    rows.append(dict(**key,rep=r,method=m,select=s,cache=mode,**dict(zip(['gather','score','assemble_or_candidates','select_or_merge','map','mla'],dt))))
            write('stages',rows);del g
        del c,shadow;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':campaign(int(sys.argv[1]),'--smoke' in sys.argv)
