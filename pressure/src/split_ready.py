"""Use one native scheduling step for acknowledged restores while runnable peers retain their KV."""
import json
import os
from pathlib import Path
import time


def install(installers):
    import kvhooks as k
    name="vllm.v1.core.sched.scheduler"
    previous=installers.get(name)
    log=Path(os.environ["PRESSURE_SPLIT_READY"])
    def load(module):
        if previous:previous(module)
        def waiting(original,self,request):
            selected=getattr(self,"_pressure_split_ids",None)
            if selected is not None and request.request_id not in selected:return False
            return original(self,request)

        def schedule(original,self,*args,**kwargs):
            ready=self.finished_recving_kv_req_ids
            seen=getattr(self,"_pressure_split_seen",None)
            if seen is None:seen=self._pressure_split_seen=set()
            seen.intersection_update(ready)
            if not ready or not self.running or len(self.running)>=self.max_num_running_reqs:
                return original(self,*args,**kwargs)
            step=self.current_step+1
            if step<=getattr(self,"_pressure_split_last",-2)+1:
                return original(self,*args,**kwargs)
            fresh=ready.difference(seen,self.failed_recving_kv_req_ids)
            selected={rid for rid in fresh if rid in self.requests and
                      self.requests[rid].status.name=="WAITING_FOR_REMOTE_KVS"}
            if not selected:return original(self,*args,**kwargs)
            seen.update(selected)
            self._pressure_split_last=step
            self._pressure_split_ids=selected
            # Preserve native scheduling queues, ownership, cadence and preemption bookkeeping.
            delayed=[]
            try:
                for request in self.running:
                    if request.next_decode_eligible_step<=step:
                        delayed.append((request,request.next_decode_eligible_step))
                        request.next_decode_eligible_step=step+1
                result=original(self,*args,**kwargs)
            finally:
                self._pressure_split_ids=None
                for request,old in delayed:
                    if request.next_decode_eligible_step==step+1:request.next_decode_eligible_step=old
            record=dict(t=time.monotonic_ns(),step=step,ready=sorted(selected),
                        delayed=[r.request_id for r,_ in delayed],issued=dict(result.num_scheduled_tokens))
            with log.open("a") as stream:stream.write(json.dumps(record,separators=(",",":"))+"\n")
            return result
        k.around(module.Scheduler,"_handle_blocked_waiting_request",waiting)
        k.around(module.Scheduler,"schedule",schedule)
    installers[name]=load
