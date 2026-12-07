"""Independent DSA reproduction on fresh queries and physical page permutations."""
from probe import SharedCase, Replay, valid, torch, D, write
import gc,json,os,random,sys
from pathlib import Path
block=int(sys.argv[1]);rng=random.Random(6809+block);flush=torch.zeros(256*2**20,device=D,dtype=torch.uint8)
x,y=[torch.cuda.Event(enable_timing=True) for i in range(2)]
for B,L,p,G in [(8,16384,100,8),(8,65536,75,8),(16,65536,100,16),(32,131072,75,16)]:
    c=SharedCase(B,L,p,G,3902+block);key=dict(block=block,B=B,L=L,pct=p,G=G,P=c.PF,S=c.S)
    valid(c,key,block)
    graphs={(m,sel):Replay(lambda e,m=m,sel=sel:c.chain(m,sel)) for m in ['A','B','C','D'] for sel in ['fi','full']}
    shadow=Replay(lambda e:c.disturb())
    choices=[(m,s,cache,i) for m,s in graphs for cache in ('cold','warm','layer') for i in range(7)]
    rng.shuffle(choices);rows=[]
    for m,s,cache,i in choices:
        g=graphs[m,s]
        if cache=='cold':flush.add_(1)
        elif cache=='layer':shadow.run()
        else:g.run()
        x.record();g.run();y.record();y.synchronize()
        rows.append(dict(**key,method=m,selector=s,cache=cache,rep=i,us=x.elapsed_time(y)*1000))
    write('chain',rows)
    for m in ['B','C','D']:
        g=Replay(lambda e:c.chain(m,'fi',e),7);times=[]
        for i in range(7):
            shadow.run();g.run();torch.cuda.synchronize()
            times.append(dict(**key,method=m,rep=i,**dict(zip(['gather','score','assembly','select','map','mla'],[a.elapsed_time(b)*1000 for a,b in zip(g.m,g.m[1:])]))))
        write('stages',times)
    del c,g,graphs,shadow;gc.collect();torch.cuda.empty_cache()
(Path(os.environ['OUT'])/'done.json').write_text(json.dumps(dict(block=block,seed=3902+block)))
