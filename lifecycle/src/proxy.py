"""Loopback observer. Forward streaming bytes as received, save only timings and hashes."""
import hashlib
import json
import os
import sys
import time
import uuid
from aiohttp import ClientSession, web

sink=open(sys.argv[1],"x",buffering=1)
upstream=sys.argv[2]
port=int(sys.argv[3])
clock=time.monotonic_ns
reference=None
if os.environ.get("KV_REFERENCE"):
    from context_inputs import ReferenceContext
    reference=ReferenceContext()
async def context(app):
    async with ClientSession(auto_decompress=False) as client:
        app["client"]=client
        yield
async def relay(req):
    data=await req.read()
    body=json.loads(data) if data else {}
    rid=req.headers.get("X-Request-Id",uuid.uuid4().hex)
    target=int(req.headers.get("X-KV-Context","0"))
    if target and reference is not None and "messages" in body:
        reference.apply(body,req.headers["X-KV-Session"],target)
        data=json.dumps(body).encode()
    headers={"Content-Type":"application/json","X-Request-Id":rid,"Accept-Encoding":"identity"}
    row=dict(rid=rid,path=req.path,start=clock(),stream=body.get("stream",False),
             prompt_sha=hashlib.sha256(data).hexdigest(),context_target=target,chunks=[])
    digest=hashlib.sha256()
    text_buffer=b""
    try:
        async with req.app["client"].request(req.method,upstream+req.path_qs,data=data,headers=headers) as resp:
            row.update(status=resp.status,headers_ns=clock())
            out=web.StreamResponse(status=resp.status,headers={"Content-Type":resp.headers.get("Content-Type","application/json")})
            await out.prepare(req)
            async for block in resp.content.iter_any():
                seen=clock()
                await out.write(block)
                text_buffer+=block
                if row["stream"]:
                    while b"\n" in text_buffer:
                        line,text_buffer=text_buffer.split(b"\n",1)
                        if not line.startswith(b"data: ") or line.rstrip().endswith(b"[DONE]"):continue
                        item=json.loads(line[6:])
                        row["server_id"]=item.get("id")
                        if item.get("usage"):row["usage"]=item["usage"]
                        for ch in item.get("choices",[]):
                            txt=ch.get("delta",{}).get("content") or ch.get("text") or ""
                            ids=ch.get("token_ids") or []
                            if txt or ids:
                                row["chunks"].append([seen,len(ids)])
                                digest.update(txt.encode())
            if not row["stream"] and resp.status==200 and data:
                item=json.loads(text_buffer)
                row.update(server_id=item.get("id"),usage=item.get("usage"))
                for ch in item.get("choices",[]):
                    digest.update((ch.get("message",{}).get("content") or ch.get("text") or "").encode())
            await out.write_eof()
            return out
    finally:
        row.update(end=clock(),output_sha=digest.hexdigest())
        sink.write(json.dumps(row,separators=(",",":"))+"\n")

app=web.Application()
app.cleanup_ctx.append(context)
app.router.add_route("*","/{tail:.*}",relay)
web.run_app(app,host="127.0.0.1",port=port,access_log=None)
