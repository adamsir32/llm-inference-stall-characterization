"""CPU-only contract test for native-first, shortcut-first and negative notifications."""
import json
import os
from dataclasses import dataclass,field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType,SimpleNamespace
import sys

def hook(cls,method,wrapper):
    original=getattr(cls,method)
    setattr(cls,method,lambda self,*a,**kw:wrapper(original,self,*a,**kw))

@dataclass
class Meta:
    completed_jobs:dict=field(default_factory=dict)
    failed_jobs:set=field(default_factory=set)
    def mark_completed(self,j):self.completed_jobs[j]=1

@dataclass
class Output:
    finished_recving:set=field(default_factory=set)
    kv_connector_worker_meta:Meta|None=None

class Worker:
    def get_finished(self):
        self._load_jobs.clear()
        return set(),self.ready

class Scheduler:
    def schedule(self):pass
    def _update_from_kv_xfer_finished(self,out):
        for j in getattr(out.kv_connector_worker_meta,"completed_jobs",{}):
            self.connector.connector_scheduler._jobs.pop(j)
        for r in out.finished_recving:
            assert r not in self.finish_history
            self.finish_history.add(r)
            self.finished_recving_kv_req_ids.add(r)

if __name__=="__main__":
    from unittest.mock import patch
    mods={}
    for name in ("kvhooks","vllm.distributed.kv_transfer.kv_connector.v1.offloading.common","vllm.v1.outputs"):
        mods[name]=ModuleType(name)
    mods["kvhooks"].around=hook
    mods["vllm.v1.outputs"].KVConnectorOutput=Output
    mods["vllm.distributed.kv_transfer.kv_connector.v1.offloading.common"].OffloadingWorkerMetadata=Meta
    with TemporaryDirectory() as d,patch.dict(sys.modules,mods),patch.dict(os.environ,{"PRESSURE_NOTICE":d,"PRESSURE_NOTICE_LOG":str(Path(d)/"log")}):
        from early_notify import install
        installers={};install(installers)
        for name,fn in installers.items():
            fn(SimpleNamespace(Scheduler=Scheduler,OffloadingConnectorWorker=Worker))
        scheduler=Scheduler()
        jobs={}
        scheduler.connector=SimpleNamespace(connector_scheduler=SimpleNamespace(_jobs=jobs))
        scheduler.requests={};scheduler.finished_recving_kv_req_ids=set();scheduler.finish_history=set()
        scheduler.schedule()
        worker=Worker()
        for j,order in enumerate(("early","native","failed","separate","aborted"),1):
            rid=f"request-{j}"
            status="FINISHED_ABORTED" if order=="aborted" else "WAITING_FOR_REMOTE_KVS"
            scheduler.requests[rid]=SimpleNamespace(status=SimpleNamespace(name=status))
            jobs[j]=SimpleNamespace(req_id=rid,pending_count=1,is_store=False,is_sync_load=False,failed=False)
            worker._load_jobs={j:rid};worker.ready={rid}
            meta=Meta({j:1},{j} if order=="failed" else set())
            worker._connector_worker_meta=meta
            assert worker.get_finished()[1]=={rid}
            if order!="native":scheduler.schedule()
            if order=="separate":
                scheduler._update_from_kv_xfer_finished(Output(set(),meta))
                scheduler._update_from_kv_xfer_finished(Output({rid},None))
            else:scheduler._update_from_kv_xfer_finished(Output({rid},meta))
            scheduler.schedule()
        assert not jobs and len(scheduler.finish_history)==5
        records=[json.loads(line) for line in (Path(d)/"log").read_text().splitlines()]
        def ids(kind):return {r["job"] for r in records if r["kind"]==kind}
        assert ids("early_applied")==ids("native_request_ack")==ids("native_job_ack")=={1,4}
        assert ids("native_path_won")=={2,5} and 3 not in ids("worker_signal")
        print("five notification orders checked; both acknowledgements unique")
