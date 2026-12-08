"""Closed-loop source-navigation agent with bounded, read-only tools. No generated code is executed."""
import argparse
import ast
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import threading
import time
import requests

clock=time.monotonic_ns
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def input_tasks(source):
    modules=["v1/core/sched/scheduler.py","v1/core/kv_cache_manager.py","v1/core/block_pool.py",
             "v1/kv_offload/cpu/gpu_worker.py","v1/kv_offload/cpu/manager.py",
             "distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py",
             "v1/worker/gpu/model_runner.py","v1/worker/gpu/input_batch.py"]
    tasks=[]
    for name in modules:
        path=source/name
        if not path.exists():continue
        data=path.read_text(); tree=ast.parse(data)
        functions=[n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))
                   and len(n.args.args)>=2 and n.end_lineno-n.lineno>=6 and n.name!="__init__"]
        for func in sorted(functions,key=lambda n:n.name)[:22]:
            arg=next((a.arg for a in func.args.args if a.arg not in ("self","cls")),None)
            if arg:tasks.append((name,func.name,arg,func.lineno))
    return tasks,modules

def ask(url,msg,num,rid,choices=None):
    body=dict(model="llama-3.1-8b-base",messages=msg,temperature=0,max_tokens=num,stream=True,
              stream_options={"include_usage":True},return_token_ids=True,seed=42)
    if choices is not None:body["structured_outputs"]={"choice":choices}
    row=dict(rid=rid,arr=clock(),input_sha=digest(json.dumps(body,sort_keys=True)),chunks=[],ids=[],usage={})
    text=[]
    with requests.post(url+"/v1/chat/completions",headers={"X-Request-Id":rid},json=body,stream=True,timeout=420) as res:
        res.raise_for_status()
        for line in res.iter_lines(chunk_size=1):
            if not line.startswith(b"data: ") or line.endswith(b"[DONE]"):continue
            point=clock();v=json.loads(line[6:])
            if v.get("usage"):row["usage"]=v["usage"]
            for choice in v.get("choices",[]):
                part=choice.get("delta",{}).get("content") or ""
                ids=choice.get("token_ids") or []
                if part or ids:
                    row["chunks"].append([point,len(ids)]);row["ids"].extend(ids);text.append(part)
    row["end"]=clock();row["output"]="".join(text);row["output_sha"]=digest(row["output"])
    return row

def run_one(args,slot,barrier,tasks,modules):
    task=tasks[(slot*17+5)%len(tasks)]
    mod,func,answer,lineno=task
    session=f"source-{slot}"
    prefix=f"audit-r{args.rep}-b{args.b}-g{args.gap}-{'schema' if args.structured else 'free'}-{slot}"
    row=dict(session=session,task=mod+"#"+func,expected=answer,protocol="schema" if args.structured else "free",requests=[],tools=[])
    question=f"In {mod}, what is the first explicitly declared argument other than self or cls of {func} at line {lineno}? Give the exact identifier. Use the source navigation tool."
    messages=[dict(role="user",content=question+"\nChoose a tool: read_module or find_definition. For checking coding conventions, read_module returns the module. Reply with the tool name.")]
    barrier.wait()
    if args.gap:time.sleep(slot*args.gap/1000)
    row["start"]=clock()
    try:
        first=ask(args.url,messages,12,prefix+"-choose",["read_module","find_definition"] if args.structured else None);row["requests"].append(first)
        action="find_definition" if re.search(r"\bfind_definition\b",first["output"]) and not re.search(r"\bread_module\b",first["output"]) else "read_module"
        start,ct=clock(),time.thread_time_ns()
        data=(args.source/mod).read_text();syntax=ast.parse(data)
        if action=="find_definition":
            fun=next(n for n in ast.walk(syntax) if getattr(n,"name",None)==func and n.lineno==lineno)
            observation=ast.get_source_segment(data,fun)
        elif len(data.encode())<=155000:
            observation=data
        else:
            # A source viewer returns a line window around the requested declaration.
            lines=data.splitlines(keepends=True)
            lo=max(0,lineno-800);observation="".join(lines[lo:lo+1750])
        row["tools"].append(dict(name=action,start=start,end=clock(),thread=time.thread_time_ns()-ct,bytes=len(observation.encode()),sha=digest(observation)))
        messages.extend([dict(role="assistant",content=first["output"]),dict(role="user",content="Source viewer output:\n"+observation+"\n"+question)])
        generation_limit=(12,24,48,96)[slot%4]
        response=ask(args.url,messages,generation_limit,prefix+"-answer");row["requests"].append(response)
        start,ct=clock(),time.thread_time_ns()
        compile(data,mod,"exec")
        row["tools"].append(dict(name="compile_syntax",start=start,end=clock(),thread=time.thread_time_ns()-ct,bytes=len(data.encode()),sha=digest(data)))
        messages.append(dict(role="assistant",content=response["output"]))
        if slot%4==3:
            start,ct=clock(),time.thread_time_ns()
            callers=[n for n in ast.walk(syntax) if isinstance(n,ast.Call) and getattr(n.func,"attr",getattr(n.func,"id",None))==func]
            lines=data.splitlines()
            excerpt="\n".join(lines[c.lineno-1] for c in callers[:12])
            row["tools"].append(dict(name="find_callers",start=start,end=clock(),thread=time.thread_time_ns()-ct,bytes=len(data.encode()),sha=digest(excerpt)))
            messages.append(dict(role="user",content="Static call sites in this module:\n"+excerpt+"\nVerify your answer against the signature."))
            checked=ask(args.url,messages,24,prefix+"-check");row["requests"].append(checked)
            messages.append(dict(role="assistant",content=checked["output"]))
        messages.append(dict(role="user",content="The syntax check passed. Give only the identifier in your final answer."))
        # The output schema contains all formal identifiers in the module. Its construction
        # does not depend on the target function or expected answer.
        options=sorted({node.arg for node in ast.walk(syntax) if isinstance(node,ast.arg) and node.arg not in ("self","cls")}) if args.structured else None
        row["allowed_identifiers"]=len(options) if options is not None else None
        last=ask(args.url,messages,48 if options else 16,prefix+"-confirm",options);row["requests"].append(last)
        row["exact"]=last["output"].strip(" \'`\n.\t\"")==answer
        row["contains"]=answer in re.findall(r"[A-Za-z_]\w*",last["output"])
        from source_eval import score
        row.update(score(row))
    except Exception as exc:row["error"]=repr(exc)
    row["end"]=clock()
    (args.out/(session+".json")).write_text(json.dumps(row,separators=(",",":")))
    return "error" not in row
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("url");p.add_argument("source",type=Path);p.add_argument("out",type=Path);p.add_argument("b",type=int);p.add_argument("rep",type=int);p.add_argument("gap",type=int)
    p.add_argument("--structured",action="store_true")
    a=p.parse_args();tasks,mods=input_tasks(a.source)
    barrier=threading.Barrier(a.b)
    with cf.ThreadPoolExecutor(a.b) as pool:
        futures=[pool.submit(run_one,a,j,barrier,tasks,mods) for j in range(a.b)]
        good=sum(f.result() for f in futures)
    if good!=a.b:raise RuntimeError(f"{good}/{a.b} complete")
