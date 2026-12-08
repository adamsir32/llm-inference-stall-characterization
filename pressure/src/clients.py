"""Linux client launcher. Workers share immutable Python imports via fork, never an HTTP client."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("count", type=int)
parser.add_argument("target", type=int)
parser.add_argument("rep", type=int)
parser.add_argument("gap_ms", type=int)
parser.add_argument("wait_ms", type=int)
args = parser.parse_args()
historical = Path(os.environ["HISTORY"]) / "src"
os.environ["AGENT_API_BASE"] = os.environ["SERVICE_URL"] + "/v1"
source = Path(os.environ["AGENT_SOURCE"])
sys.path[:0] = [str(source), str(source / "coding/src"), str(historical)]
import httpx
import langchain_openai
import study_trace
from agents import workload
from src.agents.ReAct import react
from src.agents.LATS.hotpotqa import search
import run_agent

families = ["react", "lats", "mini"]
children = {}
for slot in range(args.count):
    family = families[(slot + args.rep) % len(families)]
    name = f"{family}-{slot}"
    destination = args.out / name
    barrier = args.out / f"release-{slot}"
    child = os.fork()
    if child:
        children[child] = (slot, destination, barrier)
        continue
    with (args.out / f"client-{slot}.log").open("w", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            deadline_override=os.environ.get("PRESSURE_CLIENT_READ_SECONDS")
            if args.target>=65536 or deadline_override:
                read_seconds=int(deadline_override or 420)
                send0=httpx.Client.send
                def update_read(request):
                    if str(request.url).startswith(os.environ["SERVICE_URL"]):
                        limits=request.extensions.setdefault("timeout",{})
                        limits["read"]=read_seconds
                def long_read(self,request,*a,**kw):
                    update_read(request)
                    return send0(self,request,*a,**kw)
                httpx.Client.send=long_read
                if deadline_override:
                    async_send0=httpx.AsyncClient.send
                    async def long_async_read(self,request,*a,**kw):
                        update_read(request)
                        return await async_send0(self,request,*a,**kw)
                    httpx.AsyncClient.send=long_async_read
            # A nonzero sentinel sends the session header on native-length requests too.
            sys.argv = ["agent.py", family, str((slot + args.rep) % 6), str(destination),
                        str(barrier), "--context", str(args.target or 1), "--wait-ms", str(args.wait_ms)]
            runpy.run_path(str(historical / "agent.py"), run_name="__main__")
            code = 0
        except SystemExit as err:
            code = int(err.code or 0)
        except BaseException:
            import traceback
            traceback.print_exc()
            code = 1
    os._exit(code)
deadline = time.monotonic() + 150
while not all((dest / "ready").exists() for _, dest, _ in children.values()):
    if time.monotonic() > deadline:
        raise TimeoutError("agent ready")
    time.sleep(.05)
release = time.monotonic_ns()
for slot, dest, barrier in children.values():
    target_release = release + args.gap_ms * slot * 1_000_000
    time.sleep(max(0, (target_release - time.monotonic_ns()) / 1e9))
    barrier.touch()
codes = {}
for child, (slot, dest, _) in children.items():
    _, status = os.waitpid(child, 0)
    codes[dest.name] = os.waitstatus_to_exitcode(status)
(args.out / "exit.json").write_text(json.dumps(codes))
if any(codes.values()):
    raise RuntimeError(codes)
