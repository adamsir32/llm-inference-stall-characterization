"""Record the imported PR modules at startup and own deferred slices by their pending job during profiling."""
import hashlib
import json
import os
from pathlib import Path

import kvhooks as k


def install(installers,observed):
    output=Path(os.environ["PRESSURE_RUNTIME_PROBE"])
    pr=os.environ["PRESSURE_RUNTIME_PR"]
    modules=["vllm.v1.kv_offload.cpu.gpu_worker"]
    if pr=="69923":modules+=["vllm.v1.worker.gpu.buffer_utils","vllm.v1.worker.gpu.model_runner"]
    if pr=="66511":modules+=["vllm.v1.kv_offload.cpu.load_path_autotune","vllm.v1.kv_offload.cpu.swap_blocks_triton"]

    def write(kind,**fields):
        with (output/f"imports-{os.getpid()}.jsonl").open("a") as f:
            f.write(json.dumps(dict(kind=kind,pr=pr,**fields))+"\n")

    def attach(name,previous):
        def apply(mod):
            if previous:previous(mod)
            source=Path(mod.__file__)
            write("module",name=name,overlay=("import-"+pr) in source.parts,
                  sha256=hashlib.sha256(source.read_bytes()).hexdigest())
            if not name.endswith("cpu.gpu_worker"):return
            cls=mod.SingleDirectionOffloadingHandler
            def init(original,self,*a,**kw):
                result=original(self,*a,**kw)
                write("handler",h2d=not self.gpu_to_cpu,
                      submit_limit=getattr(self,"max_descriptors_per_submit",None),
                      outstanding_limit=getattr(self,"max_inflight_descriptors",None))
                if not (observed and hasattr(self,"_submit_pending")):return result
                submit=self._swap_blocks_batch
                def owned(src,dst,sizes,**options):
                    if not self._pending:return submit(src,dst,sizes,**options)
                    head=self._pending[0];previous_job=getattr(k.local,"job",None)
                    k.local.job=int(head.job_id)
                    try:
                        if not self.gpu_to_cpu:
                            k.emit("pr_slice",job=int(head.job_id),entries=len(sizes),offset=head.next_op,
                                total_entries=head.num_ops,other_pending=len(self._pending)-1,
                                prior_inflight_entries=sum(n for _,n in getattr(self,"_inflight",())))
                        return submit(src,dst,sizes,**options)
                    finally:k.local.job=previous_job
                self._swap_blocks_batch=owned
                return result
            k.around(cls,"__init__",init)
        return apply
    for name in modules:installers[name]=attach(name,installers.get(name))
