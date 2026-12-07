"""Separate same-model output comparisons by API capability and reference backend."""
from common import *

def main():
    checks=[]
    for d in sorted(R.glob('http_*')):
        if not complete(d):continue
        _,fw,m,b=d.name.split('_')
        if fw!='sglang':continue
        by={}
        normal=R/f'sg_{m}_normal_{b}'
        if not complete(normal):continue
        for r in read(normal/'direct.csv'):
            by[r['B'],r['L'],r['rep'],r['rid']]=r
        for r in read(d/'http.csv'):
            key=tuple(r[k] for k in ['B','L','rep','rid'])
            other=by.get(key)
            if other:
                checks.append(dict(run=d.name,model=m,block=b,B=r['B'],L=r['L'],rep=r['rep'],rid=r['rid'],same_length=int(r['count']==other['tokens']),same_text=int(r['text_sha']==other['text_sha'])))
    write('sglang_http_checks.csv',checks)
if __name__=='__main__':main()
