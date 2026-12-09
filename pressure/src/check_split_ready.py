"""Check one-step separation, cancellation/failure handling and native progress on CPU."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from split_ready import install

class Scheduler:
    def _handle_blocked_waiting_request(self,req):
        return req.status.name=="WAITING" or req.request_id in self.finished_recving_kv_req_ids

    def schedule(self,fail=False):
        self.current_step+=1
        issued={r.request_id:1 for r in self.running if r.next_decode_eligible_step<=self.current_step}
        for rid in list(self.waiting):
            r=self.requests[rid]
            if self._handle_blocked_waiting_request(r):
                issued[rid]=1
                self.finished_recving_kv_req_ids.discard(rid)
                self.waiting.remove(rid)
        if fail:raise RuntimeError("test exception")
        return SimpleNamespace(num_scheduled_tokens=issued)

def remote(name):
    return SimpleNamespace(request_id=name,status=SimpleNamespace(name="WAITING_FOR_REMOTE_KVS"))

with TemporaryDirectory() as tmp:
    path=Path(tmp)/"split.jsonl";os.environ["PRESSURE_SPLIT_READY"]=str(path)
    hooks={};install(hooks);hooks["vllm.v1.core.sched.scheduler"](SimpleNamespace(Scheduler=Scheduler))
    s=Scheduler();s.current_step=0;s.max_num_running_reqs=12
    peer=SimpleNamespace(request_id="peer",next_decode_eligible_step=0)
    slow=SimpleNamespace(request_id="later",next_decode_eligible_step=15)
    s.running=[peer,slow];s.requests={r:remote(r) for r in ("a","b","failed","absent_ack")}
    s.requests["ordinary"]=SimpleNamespace(request_id="ordinary",status=SimpleNamespace(name="WAITING"))
    s.waiting=["ordinary","failed","absent_ack","a","b"]
    s.finished_recving_kv_req_ids={"a","failed","cancelled"};s.failed_recving_kv_req_ids={"failed"}
    assert s.schedule().num_scheduled_tokens=={"a":1}
    assert peer.next_decode_eligible_step==0 and slow.next_decode_eligible_step==15
    s.finished_recving_kv_req_ids.add("b")
    assert set(s.schedule().num_scheduled_tokens)=={"peer","ordinary","failed","b"}
    assert s.schedule().num_scheduled_tokens=={"peer":1}
    s.finished_recving_kv_req_ids.add("absent_ack")
    try:s.schedule(fail=True)
    except RuntimeError:pass
    else:raise AssertionError("missing propagated failure")
    assert s._pressure_split_ids is None and peer.next_decode_eligible_step==0
    row=json.loads(path.read_text().strip())
    assert row["ready"]==["a"] and row["issued"]=={"a":1} and row["delayed"]==["peer"]
print("split-ready scheduler contract passed")
