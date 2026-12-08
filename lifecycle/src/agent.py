"""Run one historical real agent per process at a common process barrier."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time

args=argparse.ArgumentParser()
args.add_argument("agent",choices=["react","lats","mini"])
args.add_argument("task",type=int)
args.add_argument("out",type=Path)
args.add_argument("barrier",type=Path)
args.add_argument("--wait-ms",type=int,default=0)
args.add_argument("--context",type=int,default=0)
a=args.parse_args()
if a.context:
    import httpx
    sync_send=httpx.Client.send
    async_send=httpx.AsyncClient.send
    def tag(req):
        if str(req.url).startswith(os.environ["SERVICE_URL"]):
            req.headers.update({"X-KV-Session":a.out.name,"X-KV-Context":str(a.context)})
    def send(self,request,*args,**kwargs):
        tag(request)
        return sync_send(self,request,*args,**kwargs)
    async def asend(self,request,*args,**kwargs):
        tag(request)
        return await async_send(self,request,*args,**kwargs)
    httpx.Client.send=send
    httpx.AsyncClient.send=asend
original=Path(os.environ["AGENT_SOURCE"])
sys.path.insert(0,str(original))
import study_trace
span=study_trace.span
@contextlib.contextmanager
def with_tool_delay(kind,name,**kw):
    with span(kind,name,**kw) as event:
        yield event
        if kind=="tool" and a.wait_ms:
            with span("controlled_wait","tool_latency",ms=a.wait_ms):
                time.sleep(a.wait_ms/1000)
study_trace.span=with_tool_delay
a.out.mkdir(parents=True,exist_ok=False)
os.environ["AGENT_API_BASE"]=os.environ["SERVICE_URL"]+"/v1"
if a.agent=="mini":
    sys.path.insert(0,str(original/"coding/src"))
    import run_agent as mini
    # Original code uses a fixed port and puts artifacts under its historical tree.
    mini.ROOT=a.out
    original_init=mini.LocalModel.__init__
    def init(self):
        original_init(self)
        self.session.base_url=os.environ["SERVICE_URL"]
    mini.LocalModel.__init__=init
else:
    from agents.workload import run,TASKS
    import langchain_openai
    from src.agents.ReAct import react
    from src.agents.LATS.hotpotqa import search
(a.out/"ready").touch()
deadline=time.monotonic()+180
while not a.barrier.exists():
    if time.monotonic()>deadline:raise TimeoutError("agent release")
    time.sleep(.005)
if a.agent=="mini":
    sys.argv=["run_agent.py",str(a.task%6),"0","formal"]
    raise SystemExit(mini.main())
task=TASKS[a.agent][a.task%len(TASKS[a.agent])]
with study_trace.scope(a.out/"events.jsonl",a.out.name,task,a.agent,profiled=False) as ev:
    result=run(a.agent,task)
    ev["success"]=result.get("success")
(a.out/"result.json").write_text(json.dumps(result,default=str))
