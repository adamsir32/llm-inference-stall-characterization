"""Repeat native alignment controls after explicitly initializing the Prometheus counter."""
from run_suite import attempt,run,root,env
import json
import os
import time
env["KV_COUNT_BASELINE"]="1"
os.environ["KV_COUNT_BASELINE"]="1"
for rep in range(3):
    label=f"alignment-counted-native-r{rep}-obs0"
    old=list((root/"raw"/label).glob("*/alignment.jsonl"))
    if old:
        k="vllm:kv_offload_load_bytes_total"
        rows=[json.loads(line) for line in old[-1].read_text().splitlines()]
        if len(rows)!=27 or not all(k in r["before"] and k in r["after"] for r in rows):
            label=f"alignment-counted-verified-native-r{rep}-obs0"
    attempt(label,run,label,rep,False,"native",8,[],False,False,(),False,True)
(root/"private/alignment-counted-finished").write_text(str(time.time())+"\n")
