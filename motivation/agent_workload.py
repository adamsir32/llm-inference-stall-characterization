"""Three ordered real sessions with reproducible public token IDs respecting the recorded prefix tree."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

def load_cases():
    sessions=json.loads(gzip.decompress((Path(__file__).parent/"raw/agent_paths.json.gz").read_bytes()))
    cases=[(s["id"],s["requests"][:5]) for s in sessions[:3]]
    corpus={}
    for si,(session,requests) in enumerate(cases):
        prefix={}
        for index,r in enumerate(requests):
            ids=[]
            for node in r["path"]:
                if node not in prefix:prefix[node]=np.random.default_rng(31001+si*1000000+node).integers(100,20000,64).tolist()
                ids.extend(prefix[node])
            ids.extend(np.random.default_rng(30477+si*2000000+index).integers(20000,30000,r["input"]-len(ids)).tolist())
            corpus[session,index]=ids
    return cases,corpus

def token_hash(ids):
    return hashlib.sha256(np.asarray(ids,dtype="<i4").tobytes()).hexdigest()
