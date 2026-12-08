"""Single-rank shortcut for successful native worker notifications, drained on the scheduler thread."""
import json
import os
from dataclasses import replace
from pathlib import Path
import socket
import time

import kvhooks as k


def install(installers):
    directory=Path(os.environ["PRESSURE_NOTICE"])
    address=str(directory/"ready.sock")
    if len(os.fsencode(address))>=108:
        raise ValueError("Unix datagram address is too long")

    def log(event,jid,rid):
        with Path(os.environ["PRESSURE_NOTICE_LOG"]).open("a") as stream:
            stream.write(json.dumps(dict(kind=event,t=time.monotonic_ns(),job=jid,rid=rid))+"\n")

    worker_module="vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker"
    old_worker=installers.get(worker_module)

    def worker(mod):
        if old_worker:old_worker(mod)
        sender=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
        sender.setblocking(False)

        def finished(original,self,*args,**kwargs):
            pending=dict(self._load_jobs)
            result=original(self,*args,**kwargs)
            ready=result[1] or set()
            if not ready:return result
            meta=self._connector_worker_meta
            for jid,rid in pending.items():
                if rid not in ready or jid in meta.failed_jobs or meta.completed_jobs.get(jid)!=1:
                    continue
                try:
                    sender.sendto(json.dumps([jid,rid]).encode(),address)
                except (BlockingIOError,FileNotFoundError,ConnectionRefusedError):
                    continue
                log("worker_signal",jid,rid)
            return result
        k.around(mod.OffloadingConnectorWorker,"get_finished",finished)

    sched_module="vllm.v1.core.sched.scheduler"
    old_sched=installers.get(sched_module)

    def scheduler(mod):
        if old_sched:old_sched(mod)
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingWorkerMetadata
        from vllm.v1.outputs import KVConnectorOutput

        receiver=None
        late_jobs={}
        late_requests={}

        def deduplicate(original,self,output):
            meta=output.kv_connector_worker_meta
            received=output.finished_recving or set()
            duplicate_rids=received & late_requests.keys()
            duplicate_jobs=set(meta.completed_jobs)&late_jobs.keys() if isinstance(meta,OffloadingWorkerMetadata) else set()
            changes={}
            if duplicate_rids:
                changes["finished_recving"]=received-duplicate_rids
                for rid in duplicate_rids:
                    log("native_request_ack",late_requests.pop(rid),rid)
            if duplicate_jobs:
                assert not (duplicate_jobs & meta.failed_jobs)
                assert all(meta.completed_jobs[jid]==1 for jid in duplicate_jobs)
                changes["kv_connector_worker_meta"]=replace(meta,completed_jobs={j:v for j,v in meta.completed_jobs.items() if j not in duplicate_jobs})
                for jid in duplicate_jobs:log("native_job_ack",jid,late_jobs.pop(jid))
            return original(self,replace(output,**changes) if changes else output)

        def schedule(original,self,*args,**kwargs):
            nonlocal receiver
            if receiver is None:
                receiver=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
                receiver.bind(address)
                receiver.setblocking(False)
            while True:
                try:packet=receiver.recv(16384)
                except BlockingIOError:break
                jid,rid=json.loads(packet)
                connector=getattr(self.connector,"connector_scheduler",None)
                job=connector._jobs.get(jid) if connector is not None else None
                req=self.requests.get(rid)
                if (job is None or job.req_id!=rid or job.pending_count!=1 or job.is_store or job.is_sync_load
                        or job.failed or req is None or req.status.name!="WAITING_FOR_REMOTE_KVS"
                        or rid in self.finished_recving_kv_req_ids or rid in late_requests):
                    log("native_path_won",jid,rid)
                    continue
                meta=OffloadingWorkerMetadata()
                meta.mark_completed(jid)
                self._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={rid},kv_connector_worker_meta=meta))
                late_jobs[jid]=rid
                late_requests[rid]=jid
                log("early_applied",jid,rid)
            return original(self,*args,**kwargs)

        k.around(mod.Scheduler,"_update_from_kv_xfer_finished",deduplicate)
        k.around(mod.Scheduler,"schedule",schedule)

    installers[worker_module]=worker
    installers[sched_module]=scheduler
