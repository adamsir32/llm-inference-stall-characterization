"""Poll completion events without consuming native notifications. Only enabled in separate profiling runs."""
import threading
import time
import os
import kvhooks as k

def install_probe(installers):
    name="vllm.v1.kv_offload.cpu.gpu_worker";base=installers.get(name)
    def attach(mod):
        if base:base(mod)
        jobs=[];lock=threading.Lock();thread=None
        def poll():
            while True:
                with lock:current=list(jobs)
                for entry in current:
                    jid,event,last,added=entry
                    start=time.monotonic_ns()
                    if event.query():
                        k.emit("early_ready",job=jid,lo=last,hi=time.monotonic_ns(),added=added)
                        with lock:jobs.remove(entry)
                    else:entry[2]=start
                time.sleep(.00025 if current else .001)
        def transfer(fn,self,job,*a,**kw):
            nonlocal thread
            value=fn(self,job,*a,**kw)
            if value and not self.gpu_to_cpu and self._transfers:
                end=self._transfers[-1].end_event
                stamp=time.monotonic_ns()
                with lock:jobs.append([int(job),end,stamp,stamp])
                if thread is None:
                    thread=threading.Thread(target=poll,daemon=True);thread.start()
            return value
        k.around(mod.SingleDirectionOffloadingHandler,"transfer_async",transfer)
    installers[name]=attach

def install_adaptive(installers):
    sched="vllm.v1.core.sched.scheduler";conn="vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler"
    s0=installers.get(sched);c0=installers.get(conn)
    def scheduler(mod):
        if s0:s0(mod)
        def step(fn,self,*a,**kw):
            k.local.busy=len(self.running)>2
            return fn(self,*a,**kw)
        k.around(mod.Scheduler,"schedule",step)
    def connector(mod):
        if c0:c0(mod)
        def reserve(fn,self,state,*a,**kw):
            if getattr(k.local,"busy",False):
                self._current_batch_sync_loads.discard(state.req.request_id)
                if os.getenv("KV_EVENT_DIR"):k.emit("policy",policy="adaptive_busy_async",rid=state.req.request_id)
                return False
            result=fn(self,state,*a,**kw)
            if os.getenv("KV_EVENT_DIR"):k.emit("policy",policy="adaptive_idle",rid=state.req.request_id,allowed=bool(result))
            return result
        k.around(mod.OffloadingConnectorScheduler,"_reserve_sync_load",reserve)
    installers[sched]=scheduler;installers[conn]=connector
