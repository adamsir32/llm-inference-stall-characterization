"""CPU contract test for immediate and fence-delayed TTL retention, CoW exclusions and forced return."""
from collections import deque
import os
from pathlib import Path
import sys
from types import SimpleNamespace as Obj

root=Path(__file__).resolve().parents[1]
for history in (os.getenv("HISTORY"),root.parent/"lifecycle",root.parent/"agent_kv_lifecycle_20261208"):
    if history and (Path(history)/"src/kvhooks.py").exists():
        sys.path.append(str(Path(history)/"src"))
        break
import deferred_release
import retention


class Pool:
    def __init__(self):
        self.num_gpu_blocks=80
        self.free_count=72
        self.returned=[]
    def get_num_free_blocks(self):
        return self.free_count
    def touch(self,blocks):
        for b in blocks:b.ref_cnt+=1
    def free_blocks(self,ordered):
        for b in ordered:
            self.returned.append(b.block_id)
            b.ref_cnt-=1
            assert b.ref_cnt>=0


class Manager:
    def __init__(self):
        self.block_pool=Pool()
    def pop_blocks_for_free(self,request):
        return request.blocks
    def get_blocks(self,rid):
        return Obj(blocks=[self.direct_blocks])
    def free(self,request):
        self.block_pool.free_blocks(reversed(request.blocks))
    def allocate_slots(self,request):
        return []


class Scheduler:
    def _drain_deferred_frees(self):
        while self.deferred_frees and self.deferred_frees[0][0]<=self.processed_step_seq:
            _,blocks=self.deferred_frees.popleft()
            self.kv_cache_manager.block_pool.free_blocks(reversed(blocks))


def main():
    events=[]
    deferred_release.k.emit=lambda kind,**fields:events.append((kind,fields))
    installers={}
    retention.install(installers)
    deferred_release.install(installers,True)
    installers["vllm.v1.core.kv_cache_manager"](Obj(KVCacheManager=Manager))
    installers["vllm.v1.core.block_pool"](Obj(BlockPool=Pool))
    installers["vllm.v1.core.sched.scheduler"](Obj(Scheduler=Scheduler))
    manager=Manager()
    scheduler=Scheduler()
    scheduler.kv_cache_manager=manager
    scheduler.deferred_frees=deque()
    def block(n):
        return Obj(block_id=n,ref_cnt=1,is_null=False,block_hash=bytes([n]))
    immediate=block(1)
    manager.direct_blocks=[immediate]
    manager.free(Obj(request_id="direct",blocks=[immediate]))
    assert immediate.ref_cnt==1
    late=[block(2),block(3)]
    cow=block(4)
    detached=manager.pop_blocks_for_free(Obj(request_id="delayed",blocks=late))
    scheduler.deferred_frees.extend([(3,[cow]),(4,detached)])
    scheduler.processed_step_seq=2
    scheduler._drain_deferred_frees()
    assert manager.block_pool.returned==[1] and not events
    scheduler.processed_step_seq=3
    scheduler._drain_deferred_frees()
    assert cow.ref_cnt==0 and len(scheduler.deferred_frees)==1 and not events
    scheduler.processed_step_seq=4
    scheduler._drain_deferred_frees()
    assert manager.block_pool.returned==[1,4,3,2] and all(b.ref_cnt==1 for b in late)
    assert len(events)==1 and events[0][1]["rid"]=="delayed" and events[0][1]["evictable"]==0
    assert not manager._pressure_pending_returns
    manager.block_pool.free_count=8
    manager.allocate_slots(Obj())
    assert all(b.ref_cnt==0 for b in [immediate,*late,cow]) and not manager._pressure_ids
    print("native return order, fence readiness, CoW exclusion and forced TTL reclaim verified")


if __name__=="__main__":main()
