"""Finite, sequential case list. Progress and interrupted attempts are durable."""
import json
from pathlib import Path
import random
import sys
import time
import traceback
from services import c,run,root

main=[(16,0,0,0),(16,8192,8,0),(32,32768,0,0),(64,16384,0,0),(128,8192,4,0),(16,65536,0,0)]
pair=[(32,32768,0,0),(64,16384,0,0)]
stress=[(32,16384,0,100),(64,8192,12,0)]
def cases(group):
    if group=="core":
        for rep in range(3):
            yield rep,"native",48,24,1,main
            yield rep,"native",48,24,0,pair
    if group=="controls":
        for rep in range(3):
            items=[("native",12,4),("native",24,24),("gpu",12,0),("limit2",12,4),("bytecap",12,4),("pr65519",12,4),("budget",12,4),("canonical",12,4)]
            random.Random(823+rep).shuffle(items)
            for mode,g,cpu in items:yield rep,mode,g,cpu,rep==0,stress
if __name__=="__main__":
    from provenance import begin_controller
    begin_controller()
    group=sys.argv[1]
    for case in cases(group):
        case=(*case[:4],case[5],int(case[4]))
        try:run(*case)
        except InterruptedError:
            c.free_gpu()
            try:run(*case)
            except Exception:
                with open("raw/failures.jsonl","a") as f:f.write(json.dumps({"case":case,"trace":traceback.format_exc()})+"\n")
        except Exception:
            with open("raw/failures.jsonl","a") as f:f.write(json.dumps({"case":case,"trace":traceback.format_exc()})+"\n")
    (root/"private"/(group+"-finished")).write_text(str(time.time()))
