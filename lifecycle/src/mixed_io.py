"""Close a cold long request amid GPU-only versus CPU-restored donor arrivals."""
import concurrent.futures as cf
import json
import random
import threading
import time
from controlled import clock,counters,request,reset_cache

def run(url,out,rep):
    cases=[(phase,arm) for phase in (0,.004,.016) for arm in ("restore","resident")]
    random.Random(109+rep).shuffle(cases)
    for phase,arm in cases:
        key=f"io-{rep}-{int(phase*1000)}ms-{arm}"
        donor=[6922]+[261,401,731,651]*2048
        writer=[5321]+[343,425,682,788]*2048
        reset_cache(url,True)
        request(url,donor,1,key+"-prime")
        request(url,[43,78],1,key+"-flush")
        if arm=="restore":reset_cache(url,False)
        before=counters(url)
        fourth=threading.Event()
        with cf.ThreadPoolExecutor(2) as pool:
            future=pool.submit(request,url,writer,8,key+"-writer0",fourth)
            if not fourth.wait(90):raise TimeoutError(key)
            time.sleep(phase)
            returned=clock()
            d=request(url,donor,8,key+"-donor0")
            w=future.result()
        after=counters(url)
        row=dict(key=key,B=1,config=[(8192,phase)],background="writer_8k",arm=arm,rep=rep,
                 tool_return=returned,donors=[d],peers=[w],before=before,after=after,
                 expected=2**30 if arm=="restore" else 0)
        with (out/"controlled.jsonl").open("a") as f:f.write(json.dumps(row,separators=(",",":"))+"\n")
