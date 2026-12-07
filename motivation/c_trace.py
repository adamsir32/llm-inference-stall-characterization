"""Deterministic replay of real prefix block IDs with bounded auxiliary VRAM and resident shared KV."""
import csv
import gzip
import json
import math
from pathlib import Path
from collections import OrderedDict

BLOCK=64
REC=18*16*128*128*4
CONV=18*3*(2*16*128+16*128)*2
STATE=REC+CONV
KV=6*2*2*256*2
# For all 18 GDN layers retain k,v (BF16), log-decay and beta (FP32).
REPLAY=BLOCK*18*(2*16*128*2+2*16*4)+CONV
ROOT=Path(__file__).resolve().parent

def synthetic():
    trials=[]
    for length in (1024,8192):
        for fan in (2,8):
            for back in (64,512):
                for fork in (.25,.75):
                    n=length//BLOCK
                    cut=int(fork*n)
                    trunk=list(range(1,n+1))
                    fresh=n+1
                    paths=[trunk]
                    for b in range(fan):
                        branch=trunk[:cut]+list(range(fresh,fresh+n-cut));fresh+=n-cut
                        paths.append(branch)
                        # A later turn extends the branch; final turn rolls back on it.
                        paths.append(branch+list(range(fresh,fresh+4)));fresh+=4
                        paths.append(branch[:max(1,n-back//BLOCK)]+list(range(fresh,fresh+6)));fresh+=6
                    req=[dict(path=p,input=len(p)*64,output=0) for p in paths]
                    trials.append(dict(id=f"synthetic_L{length}_F{fan}_rollback{back}_fork{fork}",requests=req))
    return trials

class Auxiliary:
    def __init__(self,budget):
        self.budget=budget;self.used=0;self.peak=0;self.data=OrderedDict()
    def add(self,key,size):
        if key in self.data:
            self.data.move_to_end(key)
            return 0
        while self.used+size>self.budget and self.data:
            _,old=self.data.popitem(last=False)
            self.used-=old
        if size>self.budget:return 0
        self.data[key]=size;self.used+=size;self.peak=max(self.peak,self.used)
        return size

def replay(session,policy,slots,interval=8,kv_limits=None):
    name=policy
    joint=policy.startswith("joint_")
    if joint:policy=policy.removeprefix("joint_")
    reqs=session["requests"]
    # The branch-only arm has advance knowledge of the tree, making it an optimistic comparator.
    children={};junction=set()
    for r in reqs:
        prev=0
        for node in r["path"]:
            if node!=children.setdefault(prev,node):junction.add(prev)
            prev=node
    seen=set(); tail_kv=0;cache=Auxiliary(slots*STATE)
    for i,r in enumerate(reqs):
        path=r["path"];depth=len(path);tokens=r["input"]
        # A prefix can only have a seen descendant if all ancestors were previously evaluated.
        lo,hi=0,depth
        while lo<hi:
            m=(lo+hi+1)//2
            if path[m-1] in seen:lo=m
            else:hi=m-1
        shared=lo if kv_limits is None else min(lo,kv_limits[i][0])
        hit=0;restore=0;rr=0;saved=0;replay_reads=0
        if policy!="restart":
            # A snapshot can be anywhere within a previously matched block.
            if policy=="token":
                pos_by_node={node:j*BLOCK for j,node in enumerate(path[:shared])}
                match=[(pos_by_node[node]+off,(node,off)) for node,off in cache.data if node in pos_by_node]
                if match:
                    hit,key=max(match);cache.data.move_to_end(key);restore=STATE
            else:
                # Find the deepest reachable endpoint. Only contiguous buffered blocks can extend a checkpoint.
                for j in range(shared,0,-1):
                    node=path[j-1]
                    key=(node,"s")
                    if key in cache.data:
                        cache.data.move_to_end(key);hit=j*BLOCK;restore=STATE
                        break
                    if policy=="buffer" and (node,"r") in cache.data:
                        k=j
                        while k and (path[k-1],"r") in cache.data:k-=1
                        if k==0 or (path[k-1],"s") in cache.data:
                            if k:cache.data.move_to_end((path[k-1],"s"));restore=STATE
                            for pos in range(k,j):cache.data.move_to_end((path[pos],"r"))
                            rr=(j-k)*BLOCK;replay_reads=(j-k)*REPLAY;hit=j*BLOCK
                            break
        retained_depth=depth
        if joint:
            retained_depth=kv_limits[i][2]
            evicted=kv_limits[i][3]
            for key in list(cache.data):
                if key[0] in evicted:cache.used-=cache.data.pop(key)
        if policy=="token":
            count=tokens-hit
            # All writes occur. LRU retains only the last 'slots' after a long contiguous insertion.
            if count>=slots:
                cache=Auxiliary(slots*STATE)
            for t in range(max(hit+1,tokens-slots+1),tokens+1):
                block,off=divmod(t-1,BLOCK)
                node=path[block] if block<depth else -(i+1)
                cache.add((node,off+1),STATE)
            saved=count*STATE
        elif policy!="restart":
            for j in range(hit//BLOCK+1,retained_depth+1):
                node=path[j-1]
                snapshot=(policy=="fork_oracle" and node in junction or
                          policy=="junction_online" and (j==shared or j==retained_depth) or
                          policy in ("fixed","buffer") and j%interval==0)
                if snapshot:saved+=cache.add((node,"s"),STATE)
                elif policy=="buffer":saved+=cache.add((node,"r"),REPLAY)
        seen.update(path)
        tail_kv+=max(0,tokens-depth*BLOCK)*KV
        yield dict(session=session["id"],request=i,policy=name,slots=slots,interval=interval,input=tokens,known_shared=lo*BLOCK,available_kv_prefix=shared*BLOCK,hit_tokens=hit,
                   remaining_model_tokens=tokens-hit,recurrent_replay_tokens=rr,restore_bytes=restore,replay_bytes=replay_reads,save_bytes=saved,
                   aux_peak_bytes=cache.peak,retained_kv_bytes=len(seen)*BLOCK*KV+tail_kv if kv_limits is None else kv_limits[i][1],hit=int(hit>0))

def bounded_kv(reqs,capacity):
    # Keep a prefix-closed KV tree. Newest path wins, spare space retains older paths.
    limit=capacity//(BLOCK*KV)
    resident={}
    result=[]
    for request in reqs:
        path=request["path"]
        depth=0
        for node in path:
            if node not in resident:break
            depth+=1
        nxt=dict.fromkeys(path[:limit])
        for node in resident:
            if len(nxt)>=limit:break
            nxt.setdefault(node,None)
        evicted=resident.keys()-nxt.keys()
        resident=nxt
        result.append((depth,len(resident)*BLOCK*KV,min(len(path),limit),evicted))
    return result

def main():
    data=json.loads(gzip.decompress((ROOT/"raw/agent_paths.json.gz").read_bytes()))
    with gzip.open(ROOT/"raw/c_trace.csv.gz","wt",newline="") as f:
        writer=None
        for s in data+synthetic():
            for slots in (2,8,32,128):
                for policy in ("restart","token","fork_oracle","junction_online","fixed","buffer"):
                    for interval in ((2,8,32) if policy in ("fixed","buffer") else (8,)):
                        for row in replay(s,policy,slots,interval):
                            if writer is None:
                                writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
                            assert row["hit_tokens"]<=row["known_shared"] and row["aux_peak_bytes"]<=slots*STATE
                            writer.writerow(row)
    print(len(data),"real sessions;",len(synthetic()),"synthetic workloads")
    with gzip.open(ROOT/"raw/c_budget.csv.gz","wt",newline="") as f:
        writer=None
        for s in data:
            for mib in (512,2048,8192):
                for slots in (2,8,32):
                    budget=mib*2**20
                    if slots*STATE>=budget:continue
                    kv=bounded_kv(s["requests"],budget-slots*STATE)
                    for policy in ("junction_online","fixed","buffer","joint_junction_online","joint_fixed","joint_buffer"):
                        for row in replay(s,policy,slots,8,kv):
                            row["total_budget_mib"]=mib
                            assert row["aux_peak_bytes"]+row["retained_kv_bytes"]<=budget
                            if writer is None:
                                writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
                            writer.writerow(row)
if __name__=="__main__":main()
