"""SGLang's direct Engine API. The isolated worker can optionally collect steady-state traces."""
import csv,hashlib,json,os,random,sys,time
from pathlib import Path
def main():
    import sglang as sg
    family,kind,bid=sys.argv[1:4];bidx=int(bid);out=Path(f'phase2/raw/sg_{family}_{kind}_{bid}');out.mkdir(parents=True,exist_ok=True)
    kwargs=dict(model_path=os.environ[family.upper()],dtype='bfloat16',tp_size=1,context_length=4096,mem_fraction_static=.57,cuda_graph_max_bs_decode=32,disable_radix_cache=True,disable_custom_all_reduce=True,log_level='warn')
    if kind=='sync':kwargs['disable_overlap_schedule']=True
    engine=sg.Engine(**kwargs);rows=[]
    try:
        for b in ([8] if kind not in ('normal','sync') else [1,8,32]):
            rng=random.Random(791+b+1024);ids=[[rng.randrange(80,3000) for j in range(1024)] for i in range(b)]
            def gen(n):return engine.generate(input_ids=ids,sampling_params={'temperature':0,'max_new_tokens':n,'ignore_eos':True})
            gen(8)
            if kind not in ('normal','sync'):(out/'arm').touch()
            for r in range(2 if kind in ('normal','sync') else 1):
                t=time.perf_counter_ns();res=gen(128);end=time.perf_counter_ns()
                for i,x in enumerate(res):
                    n=x['meta_info']['completion_tokens'];assert n==128
                    rows.append(dict(B=b,L=1024,rep=r,rid=i,start=t,end=end,tokens=n,text_sha=hashlib.sha256(x['text'].encode()).hexdigest(),id_sha=hashlib.sha256(str(x['output_ids']).encode()).hexdigest() if 'output_ids' in x else ''))
        with (out/'direct.csv').open('w',newline='') as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
        if kind not in ('normal','sync'):assert (out/'sg_hooks.csv').is_file()
        (out/'done.json').write_text(json.dumps({'requests':len(rows)}))
    finally:engine.shutdown()
if __name__=='__main__':main()
